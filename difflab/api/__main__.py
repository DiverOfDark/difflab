from difflab.api.serve import serve_forever
from difflab.core import events

# Guarded: ExLlamaV3 runs a large MoE's off-card experts in a spawned process, which imports this module.
if __name__ == "__main__":
    # The page watches runs rather than being one.
    events.disable()
    serve_forever()
