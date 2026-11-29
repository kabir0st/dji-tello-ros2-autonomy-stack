import collections
import queue
import socket
import threading
import time

TELLO_IP = '192.168.10.1'
CMD_PORT = 8889
CMD_REPLY_PORT = 9000

STATE_PORT = 8890

ALLOWED_WHEN_LOCKED = ('command', 'land', 'emergency', 'stop', 'streamon', 'streamoff')
BLOCKED_REPLY = 'blocked: locked out (low battery)'
# how long an urgent command's 'ok' may take: land only answers once it is on the ground
URGENT_ACK_WINDOW = {'land': 10.0}
URGENT_ACK_DEFAULT = 2.0

class TelloLink:
    def __init__(self, on_state=None, on_reply=None):
        self.addr = (TELLO_IP, CMD_PORT)
        self.on_state = on_state
        self.on_reply = on_reply
        self._cmd_lock = threading.Lock()
        self._replies = queue.Queue()
        self._running = True

        # setup
        self.ready = False        # SDK mode is on: rc is allowed
        self.locked_out = False   # low battery: only land/emergency/stop/queries
        # deadlines of urgent commands whose ack has not come back yet
        self._urgent_acks = collections.deque()


        # threads setup
        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd_sock.bind(('', CMD_REPLY_PORT))
        self.cmd_sock.settimeout(1.0)
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.state_sock.bind(('', STATE_PORT))
        self.state_sock.settimeout(1.0)
        threading.Thread(target=self._reply_loop, daemon=True).start()
        threading.Thread(target=self._state_loop, daemon=True).start()


    def _blocked(self, cmd):
        return self.locked_out and not (cmd in ALLOWED_WHEN_LOCKED or cmd.endswith('?'))

    def _is_urgent_ack(self, text):
        # urgent commands skip the lock, so their ack can arrive while send() waits for
        # its own reply; claim it here so send() never returns it
        now = time.time()
        while self._urgent_acks and self._urgent_acks[0] < now:
            self._urgent_acks.popleft()   # ack lost or never sent: stop waiting for it
        if self._urgent_acks and (text == 'ok' or text.startswith('error')):
            self._urgent_acks.popleft()
            return True
        return False


    def _reply_loop(self):
        while self._running:
            try:
                data, _ = self.cmd_sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            text = data.decode('utf-8', errors='ignore').strip()
            if self._is_urgent_ack(text):
                if self.on_reply:
                    self.on_reply(text)
            # if someones else is using cmd, just push the msg to queue
            elif self._cmd_lock.locked() or self.on_reply is None:
                self._replies.put(text)
            else:
                self.on_reply(text)

    def _state_loop(self):
        while self._running:
            try:
                data, _ = self.state_sock.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            if self.on_state:
                self.on_state(data.decode('ascii', errors='ignore'), time.time())

    def send(self, cmd, timeout=3.0):
        if self._blocked(cmd):
            return BLOCKED_REPLY
        with self._cmd_lock:
            # drop late replies to earlier, timed-out commands so they can't answer this one
            while True:
                try:
                    self._replies.get_nowait()
                except queue.Empty:
                    break
            try:
                self.cmd_sock.sendto(cmd.encode(), self.addr)
                return self._replies.get(timeout=timeout)
            except queue.Empty:
                return None

    
    def send_rc(self, a, b, c, d):
        if not self.ready:
            return False
        if self.locked_out and (a, b, c, d) != (0, 0, 0, 0):   # still allow the watchdog's stop
            return False
        self.cmd_sock.sendto(f'rc {a} {b} {c} {d}'.encode(), self.addr)
        return True

    def send_urgent(self, cmd):
        if self._blocked(cmd):
            return False
        word = cmd.split()[0] if cmd else ''
        self._urgent_acks.append(time.time() + URGENT_ACK_WINDOW.get(word, URGENT_ACK_DEFAULT))
        self.cmd_sock.sendto(cmd.encode(), self.addr)
        self.last_cmd_time = time.time()
        return True

    def close(self):
        self._running = False
        self.cmd_sock.close()
        self.state_sock.close()
