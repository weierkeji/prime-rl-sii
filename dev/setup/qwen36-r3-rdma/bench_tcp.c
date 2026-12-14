/* Optional Linux benchmark-only socket tuning, scoped to the launched process. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdlib.h>
#include <sys/socket.h>

int socket(int domain, int type, int protocol) {
    int (*open_socket)(int,int,int) = dlsym(RTLD_NEXT, "socket");
    int fd = open_socket(domain, type, protocol);
    if (fd < 0 || (domain != AF_INET && domain != AF_INET6) ||
        (type & ~(SOCK_NONBLOCK|SOCK_CLOEXEC)) != SOCK_STREAM)
        return fd;
    const char *buf = getenv("R3_SOCKET_BUFFER");
    if (buf) {
        int one = 1;
        int size = atoi(buf);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (size > 0) {
            setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));
            setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &size, sizeof(size));
        }
    }
    return fd;
}
