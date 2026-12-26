"""q11's first arm again with the flash and cudnn attention kernels switched off"""
import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
import q11
q11.ARMS = {'four': ((4,), 'full', 'kept', 128, [('full', 2), ('full', 4)])}
if __name__ == '__main__':
    q11.main()
