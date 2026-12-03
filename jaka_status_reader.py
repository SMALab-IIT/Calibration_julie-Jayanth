#!/usr/bin/env python3
"""READ-ONLY reader of the JAKA controller's status stream (TCP port 10000).

Why: the real moveit_server publishes NO /joint_states while it streams a trajectory to the controller (its publisher
uses try_lock and loses to the servo_j loop), so a --trace from /joint_states is blank for the first ~1.4 s of a line
and ~4.9 s of a circle while the arm is already moving. The controller itself pushes its status (JSON text, including
joint_actual_position = the servo-measured joint angles) on port 10000, independent of moveit_server, so reading that
stream records the motion from the very start.

Safety: this module NEVER sends a byte to the controller. It opens a TCP connection, reads, and closes. It cannot move,
enable or configure the arm. moveit_server keeps its own SDK connection; this is an extra listener.

Probe (contacts the controller, read-only; run it once to see the rate, the fields and the units):
    python3 jaka_status_reader.py --ip 192.168.0.50 --seconds 3
Used by axis_move.py / model_move.py / ik_distance_check.py / ik_circle_complete_check.py with --status-ip IP.
"""
import argparse
import json
import socket
import threading
import time

import numpy as np

STATUS_PORT = 10000
JOINT_KEY = 'joint_actual_position'          # the 6 measured joint angles (JAKA TCP/IP protocol; degrees)
CART_KEY = 'actual_position'                 # the controller's own measured TCP pose: x y z [mm], rx ry rz [deg]
CONNECT_TIMEOUT_S = 2.0
RECV_BYTES = 65536


class JsonSplitter:
    """Cuts a TCP byte stream into complete top-level JSON objects (TCP has no message borders: one recv can hold
    half a message or several). Counts braces outside strings."""

    def __init__(self):
        self.buf, self.depth, self.in_str, self.esc, self.start = bytearray(), 0, False, False, -1
        self.scan = 0

    def feed(self, data):
        self.buf += data
        out = []
        i = self.scan
        while i < len(self.buf):
            c = self.buf[i]
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif c == 0x5C:              # backslash
                    self.esc = True
                elif c == 0x22:              # "
                    self.in_str = False
            elif c == 0x22:
                self.in_str = True
            elif c == 0x7B:                  # {
                if self.depth == 0:
                    self.start = i
                self.depth += 1
            elif c == 0x7D and self.depth > 0:   # }
                self.depth -= 1
                if self.depth == 0 and self.start >= 0:
                    out.append(bytes(self.buf[self.start:i + 1]))
                    self.start = -1
            i += 1
        if self.depth == 0:                  # nothing open: drop what was consumed
            del self.buf[:]
            self.scan = 0
        else:                                # keep the open object, rescan only the new bytes next time
            del self.buf[:self.start]
            self.scan = len(self.buf)
            self.start = 0
        return out


class StatusReader:
    """Background thread: keeps the latest status; while recording, stores (monotonic receive time, 6 joints [deg])."""

    def __init__(self, ip, port=STATUS_PORT):
        self.ip, self.port = ip, port
        self.sock, self.thread = None, None
        self.lock = threading.Lock()
        self.rec, self.recording = [], False
        self.count, self.last, self.keys, self.error = 0, None, None, None
        self.running = False
        # diagnostics (the probe prints them): bytes, objects, bad JSON, messages without usable joints
        self.n_bytes, self.n_obj, self.n_bad, self.n_nojoint, self.t_obj = 0, 0, 0, 0, []
        self.first_msg, self.bad_example, self.nojoint_example, self.first_bytes = None, None, None, b''

    def start(self):
        """Connect (read-only) and start the reader thread. Returns None, or the reason it failed."""
        try:
            self.sock = socket.create_connection((self.ip, self.port), timeout=CONNECT_TIMEOUT_S)
            self.sock.settimeout(0.5)
        except OSError as e:
            self.sock = None
            return '%s:%d: %s' % (self.ip, self.port, e)
        self.running = True
        self.thread = threading.Thread(target=self._loop, name='jaka-status', daemon=True)
        self.thread.start()
        return None

    def _loop(self):
        sp = JsonSplitter()
        while self.running:
            try:
                data = self.sock.recv(RECV_BYTES)
            except socket.timeout:
                continue
            except OSError as e:
                self.error = str(e)
                break
            if not data:
                self.error = 'the controller closed the connection'
                break
            now = time.monotonic()
            self.n_bytes += len(data)
            if len(self.first_bytes) < 4000:
                self.first_bytes += data[:4000 - len(self.first_bytes)]
            for blob in sp.feed(data):
                self.n_obj += 1
                if len(self.t_obj) < 100000:
                    self.t_obj.append(now)
                try:
                    msg = json.loads(blob)
                except ValueError as e:
                    self.n_bad += 1
                    if self.bad_example is None:
                        self.bad_example = '%s | %r ... %r' % (e, blob[:300], blob[-200:])
                    continue
                if not isinstance(msg, dict):
                    self.n_nojoint += 1
                    continue
                if self.keys is None:
                    self.keys = list(msg.keys())
                    self.first_msg = msg
                q = msg.get(JOINT_KEY)
                try:
                    q = [float(v) for v in q[:6]] if isinstance(q, (list, tuple)) and len(q) >= 6 else None
                except (TypeError, ValueError):
                    q = None
                if q is None:
                    self.n_nojoint += 1
                    if self.nojoint_example is None:
                        self.nojoint_example = '%s = %r' % (JOINT_KEY, msg.get(JOINT_KEY, '<missing>'))
                    continue
                with self.lock:
                    self.count += 1
                    self.last = (now, q)
                    if self.recording:
                        cart = msg.get(CART_KEY)
                        try:
                            cart = [float(v) for v in cart[:6]] if isinstance(cart, (list, tuple)) and len(cart) >= 6 else None
                        except (TypeError, ValueError):
                            cart = None
                        self.rec.append((now, q, cart))
        self.running = False

    def begin(self):
        with self.lock:
            self.rec, self.recording = [], True

    def end(self):
        with self.lock:
            self.recording = False
            out, self.rec = self.rec, []
        return out

    def wait_first(self, timeout=2.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.last is None and self.running:
            time.sleep(0.01)
        return self.last is not None

    def close(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ip', required=True, help='controller IP, for example 192.168.0.50 (read-only connection)')
    ap.add_argument('--port', type=int, default=STATUS_PORT)
    ap.add_argument('--seconds', type=float, default=3.0)
    a = ap.parse_args()
    r = StatusReader(a.ip, a.port)
    print('Connecting READ-ONLY to %s:%d (nothing is sent to the controller) ...' % (a.ip, a.port))
    why = r.start()
    if why:
        raise SystemExit('could not connect: %s' % why)
    r.begin()
    time.sleep(a.seconds)
    rec = r.end()
    r.close()
    print('fields in the first message (%d): %s' % (len(r.keys or []), ', '.join(r.keys or [])[:1500]))
    to = np.diff(np.array(r.t_obj)) * 1000 if len(r.t_obj) > 1 else np.zeros(0)
    print('received: %d bytes, %d JSON objects (%s), %d bad JSON, %d without 6 usable joints, %d joint samples; '
          'connection: %s' % (r.n_bytes, r.n_obj, 'gap ms median %.1f max %.1f' % (np.median(to), to.max()) if len(to) else
                              'one or none', r.n_bad, r.n_nojoint, r.count, r.error or 'open until closed by this probe'))
    if r.first_msg is not None:
        print('first message %s = %r' % (JOINT_KEY, r.first_msg.get(JOINT_KEY)))
        print('first message joint_position = %r' % (r.first_msg.get('joint_position'),))
    if r.bad_example:
        print('first bad JSON: %s' % r.bad_example)
    if r.nojoint_example:
        print('first message without usable joints: %s' % r.nojoint_example[:300])
    dump = 'status_probe_%s.txt' % time.strftime('%Y-%m-%d_%H%M%S')
    with open(dump, 'w') as f:
        f.write('first %d raw bytes:\n%r\n\nfirst message:\n%s\n' % (len(r.first_bytes), r.first_bytes,
                                                                     json.dumps(r.first_msg, indent=1)[:20000]))
    print('raw bytes + first message saved: %s' % dump)
    if len(rec) < 2:
        raise SystemExit('fewer than 2 %s samples in %.1f s' % (JOINT_KEY, a.seconds))
    t = np.array([x[0] for x in rec]); q = np.array([x[1] for x in rec])
    d = np.diff(t) * 1000
    print('%s: %d messages in %.2f s = %.1f Hz | gap ms: median %.1f, 95%% %.1f, max %.1f'
          % (JOINT_KEY, len(rec), t[-1] - t[0], (len(rec) - 1) / (t[-1] - t[0]), np.median(d), np.percentile(d, 95), d.max()))
    print('latest joints: %s  (expected in DEGREES, compare with the app J1..J6)' % ' '.join('%.3f' % v for v in q[-1]))
    print('change over the probe: %.4f deg (arm still -> ~0)' % np.abs(q[-1] - q[0]).max())


if __name__ == '__main__':
    main()
