"""Allow only explicit loopback and RFC 1918 SGLang bind addresses."""

from ipaddress import IPv4Address, IPv4Network
import sys

_NETWORKS = tuple(
    map(IPv4Network, ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
)


def private_host(host: str) -> str:
    address = IPv4Address(host)
    if str(address) != host or not any(address in net for net in _NETWORKS):
        raise ValueError("SGLang requires a loopback or RFC 1918 IPv4 address")
    return host


if __name__ == "__main__":
    private_host(sys.argv[1])
