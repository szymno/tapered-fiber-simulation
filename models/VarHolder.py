import multiprocessing

class VarHolder:
    def __init__(self, variable):
        self._lock = multiprocessing.Lock()
        self._variable = variable

    def get(self):
        with self._lock:
            return self._variable

    def set(self, variable):
        with self._lock:
            self._variable = variable