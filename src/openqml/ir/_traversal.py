"""Stack-based traversal of algorithms that suspend while visiting child bodies."""


def run_frames(function, *args):
    """Run generator frames explicitly; a yielded tuple is a child call."""
    stack = [function(*args)]
    result = None
    while stack:
        try:
            child = stack[-1].send(result)
        except StopIteration as stop:
            stack.pop()
            result = stop.value
        else:
            stack.append(function(*child))
            result = None
    return result
