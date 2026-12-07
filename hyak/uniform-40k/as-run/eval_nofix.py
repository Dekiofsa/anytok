"""One-off comparison: evaluate the step-20,000 restart on this GPU with the trainer's ORIGINAL execution
(no memory fix), to separate the effect of the memory fix from the effect of the GPU type.
Trains nothing and writes nothing into the run folder (it only reuses the wrapper's eval20000 mode)."""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location('resume_uniform_40k', sys.argv[1])
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)
load = wrapper.load_trainer


def load_without_fix(code):
    trainer, memory = load(code)

    def skipped(hypernetwork, chunk_rows=None):
        print('{"stage": "memory_fix_SKIPPED_for_this_comparison"}', flush=True)

    memory.apply_gpu_memory_fix = skipped
    return trainer, memory


wrapper.load_trainer = load_without_fix
raise SystemExit(wrapper.main(sys.argv[2:]))
