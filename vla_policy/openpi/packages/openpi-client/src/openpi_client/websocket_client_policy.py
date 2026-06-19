# vla_policy/openpi/packages/openpi-client/src/openpi_client/websocket_client_policy.py
import logging
import time
import numpy as np
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket."""

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, 
                    compression=None, 
                    max_size=None, 
                    additional_headers=headers,
                    ping_interval=None, 
                    ping_timeout=None
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)

    @override
    def infer(
        self, 
        obs: Dict, 
        noise: Optional[np.ndarray] = None, 
        **kwargs  # 🌟 直接使用 **kwargs 兜住所有扩展参数 (prev_action_chunk, num_candidates, uncond_prompt, cfg_weight 等)
    ) -> Dict:
        data = {'obs': obs}
        if noise is not None:
            data['noise'] = noise
            
        # 将所有额外参数统一打包至 'kwargs' 字典中透传
        if kwargs:
            data['kwargs'] = kwargs
            
        packed_data = self._packer.pack(data)
        
        self._ws.send(packed_data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass