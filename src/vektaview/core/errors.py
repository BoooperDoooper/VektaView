class Error(Exception):
    """Every usage error raised by VektaView."""


def fail(who, problem, fix):
    raise Error(f"[vektaview] {who}: {problem}. {fix}")