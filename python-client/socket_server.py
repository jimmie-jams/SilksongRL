import itertools
import socket
import struct
import json
import threading
from enum import IntEnum
from typing import Optional, Dict, Any

import numpy as np

import rl_core


class MessageType(IntEnum):
    # Initialize and its response are JSON, a step and its action raw numbers, an error JSON
    # Client -> Server
    INITIALIZE = 0
    STEP = 3
    # Server -> Client
    INIT_RESPONSE = 10
    ACTION_RESPONSE = 11
    ERROR = 255


# A step, little-endian: flags, reward, boss HP, episode seconds, then the observation as float32.
# Its answer is the action as int32, or nothing when done. See SocketClient.StepAsync.
STEP_HEADER = struct.Struct("<Bfif")
EPISODE_START, HAS_REWARD, DONE = 1, 2, 4


class RLSocketServer:
    """
    Serves any number of games at once, each on its own thread, all driving the one model.
    rl_core is not thread safe, so every call into it holds model_lock.
    """

    def __init__(self, host: str = 'localhost', port: int = 8000):
        self.host = host
        self.port = port
        self.model_lock = threading.Lock()
        # A connection is a game as far as training goes. One that reconnects gets a new id.
        self._client_ids = itertools.count(1)
        # Connections that have initialized, so the launcher can tell when a game it started is up
        self._initialized_clients = set()
        self._initialized_lock = threading.Lock()

    @property
    def games_initialized(self) -> int:
        """Connections that have initialized since the server started. A game that reconnects counts again."""
        with self._initialized_lock:
            return len(self._initialized_clients)

    def start(self, ready_event=None):
        """
        Serve forever. If ready_event is given it is set once we are listening, so a caller can
        wait before starting the game - the mod only retries its connection a handful of times.
        """
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen()
        print(f"[SocketServer] Listening on {self.host}:{self.port}")

        if ready_event is not None:
            ready_event.set()

        while True:
            conn, addr = server.accept()
            client_id = next(self._client_ids)
            threading.Thread(target=self.handle_client, args=(conn, addr, client_id),
                             name=f"client-{client_id}", daemon=True).start()

    def handle_client(self, conn: socket.socket, addr, client_id: int):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 131_072)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 131_072)
        print(f"[SocketServer] Client {client_id} connected from {addr}")
        try:
            while True:
                msg_type, payload = self.receive_message(conn)
                if msg_type is None:
                    break
                self.process_message(conn, client_id, msg_type, payload)
        except Exception as e:
            print(f"[SocketServer] Client {client_id} error: {e}")
        finally:
            conn.close()
            with self.model_lock:
                rl_core.remove_game(client_id)
            print(f"[SocketServer] Client {client_id} disconnected")

    def receive_message(self, conn: socket.socket):
        length_bytes = self._recv_exact(conn, 4)
        if not length_bytes:
            return None, None
        length = struct.unpack('>I', length_bytes)[0]

        msg_type_byte = self._recv_exact(conn, 1)
        if not msg_type_byte:
            return None, None
        msg_type = MessageType(msg_type_byte[0])

        payload = b''
        if length > 1:
            payload = self._recv_exact(conn, length - 1)
            if payload is None:
                return None, None

        return msg_type, payload

    def send_message(self, conn: socket.socket, msg_type: MessageType, payload: bytes):
        conn.sendall(struct.pack('>IB', 1 + len(payload), msg_type) + payload)

    def send_json(self, conn: socket.socket, msg_type: MessageType, payload: Dict[str, Any]):
        self.send_message(conn, msg_type, json.dumps(payload).encode('utf-8'))

    def _recv_exact(self, conn: socket.socket, n: int) -> Optional[bytearray]:
        data = bytearray(n)
        view = memoryview(data)
        received = 0
        while received < n:
            count = conn.recv_into(view[received:])
            if not count:
                return None
            received += count
        return data

    def process_message(self, conn: socket.socket, client_id: int, msg_type: MessageType,
                        payload: bytes):
        try:
            if msg_type == MessageType.INITIALIZE:
                self.handle_initialize(conn, client_id, json.loads(payload.decode('utf-8')))
            elif msg_type == MessageType.STEP:
                self.handle_step(conn, client_id, payload)
        except Exception as e:
            print(f"[SocketServer] Client {client_id}: error processing {msg_type.name}: {e}")
            self.send_json(conn, MessageType.ERROR, {'error': str(e)})

    def handle_initialize(self, conn: socket.socket, client_id: int, payload: Dict[str, Any]):
        boss_name = payload['boss_name']
        obs_size = payload['observation_size']
        action_space_shape = payload.get('action_space_shape')
        observation_type = payload.get('observation_type', 'vector')
        vector_obs_size = payload.get('vector_obs_size', obs_size)
        visual_width = payload.get('visual_width', 0)
        visual_height = payload.get('visual_height', 0)
        visual_frames = payload.get('visual_frames', 1)

        print(f"[SocketServer] Client {client_id} initializing for boss: {boss_name}")
        print(f"[SocketServer]   Observation size: {obs_size}, type: {observation_type}, vector size: {vector_obs_size}")
        if observation_type != 'vector':
            print(f"[SocketServer]   Visual size: {visual_width}x{visual_height}, {visual_frames} frame(s)")

        with self.model_lock:
            init_response = rl_core.initialize_model(
                obs_size,
                boss_name,
                action_space_shape,
                observation_type=observation_type,
                vector_obs_size=vector_obs_size,
                visual_w=visual_width,
                visual_h=visual_height,
                visual_f=visual_frames
            )

        response = {
            'initialized': init_response["initialized"],
            'boss_name': init_response["boss_name"],
            'observation_size': init_response["observation_size"],
            'checkpoint_loaded': init_response["checkpoint_loaded"]
        }
        self.send_json(conn, MessageType.INIT_RESPONSE, response)
        if init_response["initialized"]:
            with self._initialized_lock:
                self._initialized_clients.add(client_id)

    def handle_step(self, conn: socket.socket, client_id: int, payload: bytes):
        flags, reward, boss_hp, episode_seconds = STEP_HEADER.unpack_from(payload)
        state = np.frombuffer(payload, dtype='<f4', offset=STEP_HEADER.size)
        with self.model_lock:
            action = rl_core.step(client_id, state, bool(flags & EPISODE_START),
                                  reward if flags & HAS_REWARD else None, bool(flags & DONE),
                                  boss_hp, episode_seconds)
        self.send_message(conn, MessageType.ACTION_RESPONSE,
                          b'' if action is None else np.asarray(action, dtype='<i4').tobytes())
