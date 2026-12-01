# WHY: Check network ports
import socket
print([s for s in socket.getaddrinfo('localhost', None)])
