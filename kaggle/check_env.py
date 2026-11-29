"""
check_env.py  –  Kiểm môi trường đang chạy có đúng môi trường chuẩn của nhóm (kaggle/requirements.txt) không.

Kiểm Python và từng thư viện được pin. Lệch bất kỳ version nào thì thoát với mã 1, để notebook dừng trước khi chạy
mô hình. Dùng được cả trên máy cá nhân:

  python kaggle/check_env.py                 # kiểm, in bảng
  python kaggle/check_env.py --out env.txt   # kiểm và ghi bảng + thông tin máy ra file
"""
import argparse
import os
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQ = Path(__file__).with_name("requirements.txt")


def expected(path=REQ):
    """(python, {gói: version}) đọc từ requirements.txt; dòng '# python==x.y.z' là version Python."""
    py, pkgs = None, {}
    for line in path.read_text().splitlines():
        if m := re.match(r"#\s*python==([\d.]+)", line.strip()):
            py = m.group(1)
            continue
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==")
            pkgs[name.strip()] = ver.strip()
    return py, pkgs


def actual(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def same(want, got):
    # torch bản CPU có hậu tố "+cpu" (2.7.1+cpu): coi là cùng version
    return got is not None and got.split("+")[0] == want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    py_want, pkgs = expected()
    py_got = platform.python_version()
    rows = [("python", py_want, py_got, py_got == py_want)]
    rows += [(n, v, actual(n), same(v, actual(n))) for n, v in pkgs.items()]
    lines = [f"{'thành phần':<14}{'cần':<12}{'đang có':<16}kết quả"]
    lines += [f"{n:<14}{w:<12}{str(g):<16}{'OK' if ok else 'LỆCH'}" for n, w, g, ok in rows]
    lines += ["", f"máy: {platform.platform()}", f"cpu: {os.cpu_count()}", f"python: {sys.executable}"]
    try:
        import torch
        lines.append(f"torch cuda: {torch.cuda.is_available()} (phải là False để B5 tái lập được)")
    except ImportError:
        pass
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    bad = [n for n, _, _, ok in rows if not ok]
    if bad:
        print(f"\nMÔI TRƯỜNG LỆCH: {bad}. Không chạy mô hình cho tới khi sửa xong.")
        sys.exit(1)
    print("\nMôi trường khớp requirements.txt.")


if __name__ == "__main__":
    main()
