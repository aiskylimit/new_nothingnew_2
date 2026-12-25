"""plain tuning at 4 passes with other step sizes and a larger adapter; everything else as q11's first arm"""
import q11


class M(str):
    def __new__(cls, lr, r):
        m = super().__new__(cls, 'full')
        m.lr, m.r = lr, r
        return m


E = [('full', 2), ('full', 4)]
q11.ARMS = {
    'lrlow': ((4,), M(5e-5, 8), 'kept', 128, E),
    'lrhigh': ((4,), M(6e-4, 8), 'kept', 128, E),
    'wide': ((4,), M(2e-4, 32), 'kept', 128, E),
}

if __name__ == '__main__':
    q11.main()
