"""A small vLLM server for the rollouts, and the client used by the trainer.

`trl vllm-serve` of TRL 0.18 sends torch.dtype objects to the engine, which vLLM 0.10 refuses. Here the new weights
go through one safetensors file on the local disk: no NCCL group, no extra ports, and every update is checked.

    python -m sbrpo.vllm_server --model <folder> --port 18000
"""

import argparse
import json
import os
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

PROBE = "model.norm.weight"  # small, not fused or split by vLLM, and changed by every update


class WeightLoader:
    """Mixed into the vLLM worker (worker_extension_cls), so `self` is the worker."""

    def sbrpo_load_weights(self, path):
        from safetensors.torch import load_file

        model = self.model_runner.model
        weights = load_file(path)
        loaded = model.load_weights(iter(weights.items()))
        params = dict(model.named_parameters())
        missing = sorted(set(params) - set(loaded))
        if missing:
            raise RuntimeError(f"vLLM did not get new values for: {missing[:5]}")
        return [len(weights), float(params[PROBE].double().sum())]


def make_server(llm, port):
    """`llm` is a vllm.LLM. Requests are handled one after the other."""

    def generate(req):
        from vllm import SamplingParams

        outputs = llm.generate(req["prompts"], SamplingParams(**req["sampling"]), use_tqdm=False)
        return [list(o.token_ids) for output in outputs for o in output.outputs]

    def load_weights(req):
        result = llm.collective_rpc("sbrpo_load_weights", args=(req["path"],))[0]
        llm.reset_prefix_cache()  # cached prompts were computed with the old weights
        return result

    routes = {"/generate": generate, "/load_weights": load_weights}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, "ok")

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                self.reply(200, routes[self.path](request))
            except Exception:
                traceback.print_exc()
                self.reply(500, traceback.format_exc())

        def log_message(self, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


class VLLMClient:
    def __init__(self, port, timeout, folder):
        import requests

        self.session = requests.Session()
        self.session.trust_env = False  # never send local requests through a proxy
        self.url, self.path = f"http://127.0.0.1:{port}", os.path.join(os.path.abspath(folder), "to_vllm.safetensors")
        start = time.time()
        while True:
            try:
                self.session.get(self.url, timeout=10)
                return
            except requests.exceptions.RequestException:
                if time.time() - start > timeout:
                    raise ConnectionError(f"No vLLM server on port {port} after {timeout} seconds.")
                time.sleep(2)

    def _post(self, route, body):
        response = self.session.post(self.url + route, json=body, timeout=3600)
        if response.status_code != 200:
            raise RuntimeError(f"The vLLM server failed on {route}:\n{response.json()}")
        return response.json()

    def generate(self, prompts, guided_decoding_regex=None, **sampling):
        if guided_decoding_regex is not None:
            raise NotImplementedError("guided decoding")
        ids = self._post("/generate", {"prompts": prompts, "sampling": sampling})
        if len(ids) != len(prompts) * sampling["n"]:
            raise RuntimeError(f"Expected {len(prompts)} x {sampling['n']} responses, got {len(ids)}.")
        return ids

    def load_weights(self, named_parameters):
        from safetensors.torch import save_file

        weights = {name: p.detach().cpu().contiguous() for name, p in named_parameters}
        save_file(weights, self.path)
        n, probe = self._post("/load_weights", {"path": self.path})
        os.remove(self.path)
        expected = float(weights[PROBE].double().sum())
        if n != len(weights) or abs(probe - expected) > 1e-6 * max(1.0, abs(expected)):
            raise RuntimeError(f"vLLM has other weights than the trainer: {n} tensors, {probe} instead of {expected}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    parser.add_argument("--max_model_len", type=int, default=8192)  # longest MATH prompt 1730 + 3072 new tokens
    args = parser.parse_args()

    from vllm import LLM

    engine = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        worker_extension_cls="sbrpo.vllm_server.WeightLoader",
    )
    server = make_server(engine, args.port)  # fails here if the port is taken, before "ready"
    print("vLLM server is ready", flush=True)
    server.serve_forever()
