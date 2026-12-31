"""
# Copyright (c) 2025  PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""

import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Dict, List, Tuple

import msgpack
import numpy as np
import zmq

from fastdeploy import envs
from fastdeploy.engine.request import Request, RequestOutput
from fastdeploy.metrics.metrics import main_process_metrics
from fastdeploy.utils import get_logger

_NDARRAY_TAG = "__fd_ndarray__"


def _msgpack_default(obj):
    """Safe msgpack serializer for types not natively handled by msgpack."""
    if isinstance(obj, np.ndarray):
        return {
            _NDARRAY_TAG: True,
            "dtype": obj.dtype.str,
            "shape": list(obj.shape),
            "data": np.ascontiguousarray(obj).tobytes(),
        }
    if hasattr(obj, "tolist"):
        # paddle.Tensor and similar array-like objects
        return obj.tolist()
    if hasattr(obj, "_asdict"):
        return list(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not msgpack serializable")


def _msgpack_object_hook(obj):
    """Restore tagged numpy arrays without executing arbitrary code."""
    if isinstance(obj, dict) and obj.get(_NDARRAY_TAG) is True:
        dtype = np.dtype(obj["dtype"])
        shape = tuple(obj["shape"])
        return np.frombuffer(obj["data"], dtype=dtype).reshape(shape).copy()
    return obj


class SplitwiseConnector:
    """
    SplitwiseConnector class for managing and scheduling Splitwise tasks.
    """

    def __init__(self, cfg, worker_queue, resource_manager):
        """
        Initialize the SplitwiseConnector instance.

        Parameters:
        cfg (dict): Configuration information.
        worker_queue (object): Worker queue object.
        resource_manager (object): Resource manager object.
        """
        self.cfg = cfg
        self.local_data_parallel_id = self.cfg.parallel_config.local_data_parallel_id
        if self.cfg.parallel_config.data_parallel_size > 1:
            self.logger = get_logger(
                "splitwise_connector", f"splitwise_connector_dprank{self.local_data_parallel_id}.log"
            )
        else:
            self.logger = get_logger("splitwise_connector", "splitwise_connector.log")
        self.engine_worker_queue = worker_queue
        self.resource_manager = resource_manager
        self.current_request_ids = dict()
        self.enable_decode_cache_task = envs.FD_ENABLE_CACHE_TASK == "1"

        if self.cfg.scheduler_config.splitwise_role != "mixed":
            self.zmq_ctx = zmq.Context()
            self.push_sockets: Dict[str, zmq.Socket] = {}
            self._push_socket_locks: Dict[str, threading.Lock] = {}
            self._push_sockets_meta_lock = threading.Lock()
            self.pull_socket = None
            self.io_executor = ThreadPoolExecutor(max_workers=4)
            self._init_network()

    def _init_network(self):
        """
        init network for splitwise
        """

        self.router_socket = self.zmq_ctx.socket(zmq.ROUTER)
        self.router_socket.setsockopt(zmq.LINGER, 0)
        self.router_socket.setsockopt(zmq.SNDHWM, 1000)
        self.router_socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.logger.info(f"_init_network: bind {self.cfg.cache_config.local_pd_comm_port}")
        self.router_socket.bind(f"tcp://*:{self.cfg.cache_config.local_pd_comm_port}")

        self.poller = zmq.Poller()
        self.poller.register(self.router_socket, zmq.POLLIN)

        self.push_sockets = {}

        self.prefill_cache_info = []

    def start_receiver(self):
        """
        start receiver thread
        """
        while True:
            try:
                if hasattr(self, "poller"):
                    socks = dict(self.poller.poll(100))
                    if not socks:
                        continue
                    else:
                        self.logger.debug("start_receiver: receive %s", socks)

                    frames = self.router_socket.recv_multipart()
                    self.logger.debug("start_receiver: frames: %s", frames)
                    # message = frames[-1]
                    self.io_executor.submit(self._process_message, frames)
                    time.sleep(0.001)
                else:
                    time.sleep(5)
            except Exception as e:
                self.logger.error(f"start_receiver: Receiver error: {e}, {str(traceback.format_exc())}")
                time.sleep(1)

    def _get_push_socket(self, addr) -> Tuple[zmq.Socket, threading.Lock]:
        """
        获取或创建 DEALER socket 及其发送锁。

        Returns:
            Tuple[zmq.Socket, threading.Lock]: 目标地址对应的 socket 和保护 multipart 发送的锁。
        """
        with self._push_sockets_meta_lock:
            if addr in self.push_sockets:
                sock = self.push_sockets[addr]
                if not sock.closed:
                    return sock, self._push_socket_locks[addr]
                del self.push_sockets[addr]
                self._push_socket_locks.pop(addr, None)

        try:
            self.logger.info(f"_get_push_socket: Establishing new connection to {addr}")
            sock = self.zmq_ctx.socket(zmq.DEALER)

            # 设置连接参数
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.SNDHWM, 1000)
            sock.setsockopt(zmq.RECONNECT_IVL, 1000)
            sock.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)

            sock.setsockopt(zmq.TCP_KEEPALIVE, 1)
            sock.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 60)
            sock.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 10)

            sock.connect(f"tcp://{addr}")

            with self._push_sockets_meta_lock:
                if addr in self.push_sockets:
                    existing_sock = self.push_sockets[addr]
                    if not existing_sock.closed:
                        sock.close()
                        return existing_sock, self._push_socket_locks[addr]
                    del self.push_sockets[addr]
                    self._push_socket_locks.pop(addr, None)
                self.push_sockets[addr] = sock
                self._push_socket_locks[addr] = threading.Lock()
                return sock, self._push_socket_locks[addr]

        except zmq.ZMQError as e:
            self.logger.error(f"_get_push_socket: Connection to {addr} failed: {e}, {traceback.format_exc()}")

            raise ConnectionError(f"Failed to connect to {addr}") from e

    def _send_message(self, addr, msg_type: str, payload):
        if not addr:
            return
        try:
            message = self._serialize_message(msg_type, payload)
            try:
                self.logger.info(f"_send_message: msg_type={msg_type} addr={addr}")
                sock, lock = self._get_push_socket(addr)
                with lock:
                    if sock.closed:
                        raise ConnectionError(f"Connection to {addr} is closed")
                    sock.send_multipart(message)

                self.logger.info(f"Sent {msg_type} to {addr}")

            except ConnectionError:
                self.logger.warning(f"_send_message: Connection to {addr} not established")
            except zmq.Again:
                self.logger.warning(f"_send_message: Send queue full for {addr}")
            except Exception as e:
                self.logger.error(f"_send_message: Send to {addr} failed: {e}, {str(traceback.format_exc())}")
                main_process_metrics.inc_value("send_cache_failed_num")
                self._close_connection(addr)
        except Exception as e:
            self.logger.error(f"_send_message: Message preparation failed: {e}, {traceback.format_exc()}")

    def _close_connection(self, addr):
        """
        Close the connection to the specified address.
        """
        sock = None
        lock = None
        with self._push_sockets_meta_lock:
            if addr in self.push_sockets:
                sock = self.push_sockets.pop(addr)
                lock = self._push_socket_locks.pop(addr, None)

        if sock is not None:
            if lock is not None:
                with lock:
                    sock.close()
            else:
                sock.close()

    def send_splitwise_tasks(self, tasks: List[Request], current_id):
        """
        Prefill send splitwise tasks to decode.

        Parameters:
        tasks (list): List of tasks.
        current_id (int): Current ID.
        """
        for task in tasks:
            if task.disaggregate_info is None:
                continue

            self.current_request_ids[task.request_id] = "init"
            task.disaggregate_info["role"] = "decode"
            task.disaggregate_info["prefill_connector_port"] = self.cfg.cache_config.local_pd_comm_port
            addr = f"{task.disaggregate_info['decode_ip']}:{task.disaggregate_info['decode_connector_port']}"
            self.logger.info(f"send_splitwise_tasks: protocol=rdma, addr={addr}, task={task.request_id}")
            self._send_message(addr, "prefill", [task])

            task.disaggregate_info["role"] = "prefill"

    def send_first_token(self, prefill_msg, tasks_list):
        """
        Prefill send first token to specific port
        """
        if not isinstance(tasks_list, list):
            tasks_list = [tasks_list]

        addr = f"{prefill_msg['decode_ip']}:{prefill_msg['decode_connector_port']}"
        self.logger.info(
            f"send_first_token: send first token to decode ({addr}), {[x.request_id for x in tasks_list]}"
        )
        self._send_message(addr, "decode", tasks_list)

    def send_drop_signal(self, request_id: str, disaggregate_info: dict):
        """
        Notify the decode side that this prefill request has been dropped
        (e.g. paused gate rejected it on P). The decode side should recycle
        its scheduler entry for this request_id, otherwise it would sit
        there forever as a ghost and pause/abort drain would hang.
        """
        if not disaggregate_info:
            return
        decode_ip = disaggregate_info.get("decode_ip")
        decode_port = disaggregate_info.get("decode_connector_port")
        if not decode_ip or not decode_port:
            self.logger.warning(
                f"send_drop_signal: missing decode_ip/decode_connector_port in "
                f"disaggregate_info for {request_id}; skip"
            )
            return
        addr = f"{decode_ip}:{decode_port}"
        self.logger.info(f"send_drop_signal: addr={addr}, request_id={request_id}")
        self._send_message(addr, "drop", {"request_id": request_id})

    def check_decode_allocated(self, task):
        """Check whether the requests have been allocated resources in decode."""
        self.logger.debug(f"check_decode_allocated: {task.request_id}")
        start_time = time.time()
        if task.disaggregate_info is None:
            return True, ""
        if self.enable_decode_cache_task:
            return True, ""

        while self.current_request_ids[task.request_id] == "init":
            time.sleep(0.001)
            if time.time() - start_time > envs.FD_PREFILL_WAIT_DECODE_RESOURCE_SECONDS:
                del self.current_request_ids[task.request_id]
                return False, "prefill waits for decode resource timeout"

        msg = self.current_request_ids[task.request_id]
        del self.current_request_ids[task.request_id]
        if msg == "finished":
            return True, ""
        else:
            self.logger.error(f"check_decode_allocated: Receive_decode_allocated error: {msg}")
            return False, msg

    def send_cache_info_to_messager(self, tasks: List[Request], current_id):
        """
        Prefill sends the request with allocated block ids to cache messager by engine worker queue.

        args:
            tasks (list): List of tasks.
            current_id (int): Current id to indicate the prefill number.
        """
        cache_info = []
        for i in range(len(tasks)):
            dsg_info = tasks[i].disaggregate_info
            if dsg_info is None:
                continue

            if envs.ENABLE_V1_KVCACHE_SCHEDULER:
                info = {
                    "request_id": tasks[i].request_id,
                    "src_block_ids": tasks[i].block_tables,
                    "current_id": tasks[i].idx,
                    "need_prefill_tokens": tasks[i].need_prefill_tokens,
                }
            else:
                info = {
                    "request_id": tasks[i].request_id,
                    "src_block_ids": tasks[i].block_tables,
                    "current_id": current_id,
                }
            info.update(dsg_info)
            cache_info.append(info)

        self.logger.debug(f"send_cache_info_to_messager, {cache_info}")
        self.engine_worker_queue.put_cache_info(cache_info)

    def send_cache_info_to_prefill(self, tasks: List[Request]):
        """
        Decode sends the request with allocated block ids to prefill.

        args:
            tasks (list): List of tasks.
        """
        cache_info = dict()
        for i in range(len(tasks)):
            dsg_info = tasks[i].disaggregate_info
            if dsg_info is None:
                self.logger.debug(f"skip send_cache_infos_to_prefill, {tasks[i].request_id}")
                continue

            if tasks[i].get("error_msg", None) is not None:
                info = {
                    "request_id": tasks[i].request_id,
                    "error_msg": tasks[i].get("error_msg"),
                }
            else:
                info = {
                    "request_id": tasks[i].request_id,
                    "dest_block_ids": dsg_info["block_tables"],
                }
            addr = f"{dsg_info['prefill_ip']}:" + f"{dsg_info['prefill_connector_port']}"
            if addr not in cache_info:
                cache_info[addr] = []
            cache_info[addr].append(info)

        self.logger.debug(f"send cache info to prefill, {cache_info}")
        if len(cache_info):
            for key, info in cache_info.items():
                self._send_message(key, "cache_sync", info)

    def _serialize_message(self, msg_type: str, payload) -> List[bytes]:
        # TODO 压缩
        if msg_type == "decode" or msg_type == "prefill":
            payload = [output.to_dict() for output in payload]

        # Prepare data
        data = {"type": msg_type, "payload": payload}

        # Use msgpack instead of pickle to avoid arbitrary code execution on deserialization.
        main_bytes = msgpack.packb(data, default=_msgpack_default, use_bin_type=True)
        return [main_bytes]

    def _deserialize_message(self, frames: List[bytes]):
        """
        Deserialize message from ZMQ frames using msgpack.

        Args:
            frames: List of byte frames where:
                - frames[0]: Identity frame (sender address)
                - frames[1]: Main msgpack-encoded data structure

        Returns:
            Tuple of (message_type: str, payload: Any)
        """
        # identity = frames[0]

        if len(frames) < 2:
            raise ValueError(f"Received frames too short: expected at least 2 frames but got {len(frames)}")

        main_bytes = frames[1]
        message = msgpack.unpackb(main_bytes, object_hook=_msgpack_object_hook, raw=False)
        if not isinstance(message, dict) or "type" not in message or "payload" not in message:
            raise ValueError("Invalid splitwise message format: expected dict with 'type' and 'payload'")
        return message["type"], message["payload"]

    def _process_message(self, frames: List[bytes]):
        """
        process message
        """
        try:
            msg_type, payload = self._deserialize_message(frames)
            self.logger.info(f"_process_message: {msg_type}")

            if msg_type == "prefill":
                self._handle_prefill(payload)
            elif msg_type == "decode":
                self._handle_decode(payload)
            elif msg_type == "drop":
                self._handle_drop(payload)
            elif msg_type == "cache_sync":
                for task in payload:
                    self.logger.info(f"_process_message: cache_sync task: {task}")
                    current_status = task.get("error_msg", "finished")
                    self.current_request_ids[task["request_id"]] = current_status
                    if self.enable_decode_cache_task:
                        del self.current_request_ids[task["request_id"]]
                    if current_status == "finished":
                        self.engine_worker_queue.put_cache_info(payload)

        except Exception as e:
            self.logger.error(f"_process_message: Message processing failed: {e}, {str(traceback.format_exc())}")

    def _handle_prefill(self, tasks):
        """
        Handle prefill tasks from other nodes.
        """
        self.logger.debug(f"_handle_prefill: receive payload {tasks}")
        tasks_data = [Request.from_dict(task) for task in tasks]
        self.engine_worker_queue.put_disaggregated_tasks(("decode", tasks_data))

    def _handle_decode(self, payload):
        """
        Handle decode tasks from other nodes.
        """
        self.logger.debug(f"_handle_decode: receive payload {payload}")
        tasks = []
        for task in payload:
            tasks.append(RequestOutput.from_dict(task))
        self.engine_worker_queue.put_disaggregated_tasks(("decode", tasks))

    def _handle_drop(self, payload):
        """
        Handle drop signal from prefill: forward to engine worker queue so the
        decode engine main loop can recycle the corresponding scheduler entry.
        """
        request_id = payload.get("request_id") if isinstance(payload, dict) else None
        if not request_id:
            self.logger.warning(f"_handle_drop: invalid payload {payload}")
            return
        self.logger.info(f"_handle_drop: request_id={request_id}")
        self.engine_worker_queue.put_disaggregated_tasks(("decode_drop", [request_id]))
