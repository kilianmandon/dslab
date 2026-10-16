class ThinkSplitter:
    OPEN, CLOSE = "<|inner_prefix|>", "<|inner_suffix|>"

    def __init__(self):
        self.buf = ""
        self.in_think = False

    def feed(self, text):
        self.buf += text
        think_out, content_out = [], []

        while True:
            tag = self.CLOSE if self.in_think else self.OPEN
            idx = self.buf.find(tag)

            if idx != -1:
                (think_out if self.in_think else content_out).append(self.buf[:idx])
                self.buf = self.buf[idx+len(tag):]
                self.in_think = not self.in_think
                continue

            keep = 0
            for k in range(1, len(tag)):
                if self.buf.endswith(tag[:k]):
                    keep = k
            emit, self.buf = self.buf[:len(self.buf)-keep], self.buf[len(self.buf)-keep:]

            (think_out if self.in_think else content_out).append(emit)
            return "".join(think_out), "".join(content_out)

    def flush(self):
        out, self.buf = self.buf, ""
        return (out, "") if self.in_think else ("", out)