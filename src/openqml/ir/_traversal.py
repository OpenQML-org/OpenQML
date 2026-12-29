"""Stack-based traversal of algorithms that suspend while visiting child bodies."""


def _run(root, child_frame):
    stack = [root]
    result = None
    try:
        while stack:
            try:
                child = stack[-1].send(result)
            except StopIteration as stop:
                stack.pop()
                result = stop.value
            else:
                stack.append(child_frame(child))
                result = None
        return result
    finally:
        for frame in reversed(stack):
            frame.close()


def run_frames(function, *args):
    """Run generator frames explicitly; a yielded tuple is a child call."""
    return _run(function(*args), lambda child: function(*child))


def run_generator_frames(root):
    """Run mutually recursive generator frames without Python recursion."""
    return _run(root, lambda child: child)
