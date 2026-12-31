"""Relink the pinned GGML CUDA backend in a local build directory."""

import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

src = Path(os.environ["LLAMA_SOURCE"]).resolve()
build = Path(os.environ["LLAMA_BUILD"]).resolve()
root = build / "ggml/src/ggml-cuda"
out = Path("bin").resolve()
path = Path("CMakeFiles/ggml-cuda.dir")
folder = src / "ggml/src/ggml-cuda"
flags = []
for line in (root / path / "flags.make").read_text().splitlines():
    if line.startswith("CUDA_"):
        flags.extend(shlex.split(line.split(" = ", 1)[1]))
link = shlex.split((root / path / "link.txt").read_text())
text = (folder / "ggml-cuda.cu").read_text()


def patch(anchor, value):
    global text
    if text.count(anchor) != 1:
        raise RuntimeError("Expected llama.cpp d32e03f4, missing " + anchor)
    text = text.replace(anchor, value)


anchor = "static void evaluate_and_capture_cuda_graph("
patch(anchor, Path(__file__).with_name("backend.cuh").read_text() + "\n" + anchor)
anchor = "if (!use_cuda_graph || cuda_graph_update_required) {"
patch(
    anchor,
    anchor
    + """
            if (aq_begin(cgraph,cuda_ctx->stream())) {
                graph_evaluated_or_captured=true;
                continue;
            }""",
)
call = "ggml_cuda_compute_forward(*cuda_ctx, node)"
patch(call, "aq_run(cgraph,&i,*cuda_ctx) || " + call)
anchor = "                GGML_ASSERT(ok);\n            }\n        }\n\n#ifdef USE_CUDA_GRAPH"
patch(
    anchor,
    anchor.replace(
        "            }\n        }",
        "            }\n            aq_end(cuda_ctx->stream());\n        }",
    ),
)
with tempfile.TemporaryDirectory(dir=out) as work:
    temp = Path(work)
    unit = temp / "ggml-cuda.cu"
    unit.write_text(text)

    def compile_unit(source):
        obj = source.name + ".o"
        subprocess.run(["nvcc", *flags, f"-I{folder}", "-c", source, "-o", temp / obj], check=True)
        link[link.index(str(path / obj))] = str(temp / obj)

    if "-DGGML_CUDA_FORCE_CUBLAS" in flags:
        flags.remove("-DGGML_CUDA_FORCE_CUBLAS")
        compile_unit(folder / "mmq.cu")
    compile_unit(unit)
    link[link.index("-o") + 1] = str(out / "libggml-cuda.so")
    subprocess.run([*link, "-lcuda", "-Wl,-rpath,$ORIGIN"], cwd=root, check=True)
for lib in ("libllama", "libggml-base", "libggml-cpu", "libggml"):
    shutil.copyfile(build / "bin" / (lib + ".so"), out / (lib + ".so"))
shutil.copyfile(src / "LICENSE", out / "llama-LICENSE")
