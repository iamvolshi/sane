import os, socket, sys, base64
from urllib.parse import urlparse
proxy = urlparse(os.environ["https_proxy"])
host, port = sys.argv[1], int(sys.argv[2])
s = socket.create_connection((proxy.hostname, proxy.port), timeout=30)
auth = base64.b64encode(f"{proxy.username}:{proxy.password}".encode()).decode()
req = (f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n"
       f"Proxy-Authorization: Basic {auth}\r\nProxy-Connection: Keep-Alive\r\n\r\n")
s.sendall(req.encode())
resp = b""
while b"\r\n\r\n" not in resp:
    chunk = s.recv(4096)
    if not chunk: break
    resp += chunk
if b" 200 " not in resp.split(b"\r\n")[0]:
    sys.stderr.write(resp.decode(errors="replace")[:500]); sys.exit(1)
import select
while True:
    r,_,_ = select.select([s, sys.stdin.buffer], [], [])
    if s in r:
        d = s.recv(65536)
        if not d: break
        sys.stdout.buffer.write(d); sys.stdout.buffer.flush()
    if sys.stdin.buffer in r:
        d = sys.stdin.buffer.read1(65536)
        if not d: break
        s.sendall(d)
