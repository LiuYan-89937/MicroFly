"""独立进程发送 Gazebo 同步服务请求，避免阻塞订阅线程的 Python 回调。"""

import importlib
import multiprocessing
import time


def _serve(connection, transport_module, timeout_ms):
    node = importlib.import_module(transport_module).Node()
    try:
        while (job := connection.recv()) is not None:
            try:
                if job == 'service_list':
                    connection.send((True, list(node.service_list()), None))
                else:
                    service, request_module, request_name, response_module, response_name, payload = job
                    request_type = getattr(importlib.import_module(request_module), request_name)
                    response_type = getattr(importlib.import_module(response_module), response_name)
                    ok, response = node.request(service, request_type.FromString(payload), request_type,
                                                response_type, timeout_ms)
                    connection.send((ok, response.SerializeToString() if ok else b"", None))
            except Exception as error:
                connection.send((False, b"", repr(error)))
    finally:
        connection.close()


class GazeboRequests:
    def __init__(self, transport_module, messages_module, timeout_s):
        self.timeout_s = timeout_s
        self.messages_module = messages_module
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.worker = context.Process(target=_serve, args=(child, transport_module, round(timeout_s * 1000)))
        self.worker.start()
        child.close()

    def _exchange(self, job, service, timeout):
        self.connection.send(job)
        if not self.connection.poll(max(0., timeout)):
            raise TimeoutError(f"Gazebo 服务超时：{service}")
        ok, payload, error = self.connection.recv()
        if not ok:
            raise RuntimeError(f"Gazebo 服务失败：{service}，{error or '未收到响应'}")
        return payload

    def service_list(self, deadline):
        """Discover services on the transport node that will actually send the RPC."""
        return self._exchange('service_list', 'service_list', deadline - time.monotonic())

    def request(self, service, message, response_type):
        request_type = type(message)
        # Gazebo 生成类的 __module__ 不一定含已安装的版本号，按显式包与 proto 描述符定位。
        module = lambda cls: self.messages_module + '.' + cls.DESCRIPTOR.file.name.rsplit('/', 1)[-1].removesuffix('.proto') + '_pb2'
        job = (service, module(request_type), request_type.__name__,
               module(response_type), response_type.__name__, message.SerializeToString())
        return response_type.FromString(self._exchange(job, service, self.timeout_s))

    def close(self):
        if self.worker.is_alive():
            try:
                self.connection.send(None)
            except (BrokenPipeError, EOFError):
                pass  # 子进程已关闭管道时仍须 join，且不覆盖调用方的原始异常。
            self.worker.join(timeout=self.timeout_s)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join()
        self.connection.close()
