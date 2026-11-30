"""quantized.har의 HN 메타데이터에서 HEF VStream 이름 ↔ 논리적 ONNX 입출력 이름 매핑을 추출한다."""

import json
import sys
import tarfile
from pathlib import Path


def extract_ports(har_path: Path, out_json: Path, out_txt: Path):
    with tarfile.open(har_path) as tf:
        hn_name = next(
            m.name
            for m in tf.getmembers()
            if m.name.endswith(".hn") and not m.name.endswith((".native.hn", ".fp.hn"))
        )
        hn = json.loads(tf.extractfile(hn_name).read().decode("utf-8"))
    layers = hn["layers"]
    in_map = {}
    out_map = {}
    for lname, spec in layers.items():
        ltype = spec.get("type")
        if ltype == "input_layer":
            orig = spec["original_names"][0]
            in_map[lname] = orig
        elif ltype == "output_layer":
            # In HailoRT HEF, output vstream name is the predecessor layer name!
            pred = spec["input"][0]
            out_orig = spec.get("original_names", [])
            if out_orig and out_orig[0]:
                out_map[pred] = out_orig[0]
                continue
            orig_names = layers[pred].get("original_names", [])
            # Match logical output name (x_out, carry, new_cached_*, normalized)
            chosen = None
            for cand in orig_names:
                if cand in ("x_out", "carry", "normalized") or cand.startswith(
                    ("x_out_", "new_cached_")
                ):
                    # Strip numeric suffix added by op_named (e.g. x_out_221 -> x_out, new_cached_key_8_12 -> new_cached_key_8)
                    if cand.startswith("x_out_"):
                        chosen = "x_out"
                    elif cand.startswith("new_cached_"):
                        # new_cached_key_8_12 -> drop last _<uid> if >4 parts, wait: new_cached_nonlin_attn_8_66!
                        # All logical cache names end with _<gidx> where gidx is 0..18, followed by _<uid>
                        parts = cand.rsplit("_", 1)
                        chosen = (
                            parts[0]
                            if parts[-1].isdigit()
                            and len(parts[0].split("_")) >= 3
                            and parts[0].rsplit("_", 1)[-1].isdigit()
                            else cand
                        )
                    else:
                        chosen = cand
                    break
            if chosen is None:
                chosen = orig_names[-1] if orig_names else pred
            out_map[pred] = chosen
    payload = {"inputs": in_map, "outputs": out_map}
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    lines = [f"IN {v} {k}" for k, v in in_map.items()] + [
        f"OUT {v} {k}" for k, v in out_map.items()
    ]
    out_txt.write_text("\n".join(lines) + "\n")
    print(f"Exported ports for {har_path.parent.name}: {len(in_map)} ins, {len(out_map)} outs")
    for line in lines:
        print("  ", line)


if __name__ == "__main__":
    har = Path(sys.argv[1])
    stem = Path(sys.argv[2])
    extract_ports(har, stem.with_suffix(".ports.json"), stem.with_suffix(".ports.txt"))
