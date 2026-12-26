"""同步脚本模板；账号等配置在脚本启动时读取，不再写入生成文件。"""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def generate_scripts(output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else BASE_DIR
    scripts = {}
    for index in (1, 2):
        source = BASE_DIR / "templates" / f"script_template{index}.py.j2"
        content = source.read_text(encoding="utf-8")
        target = output_dir / f"script{index}.py"
        compile(content, str(target), "exec")
        scripts[target] = content

    for target, content in scripts.items():
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            with target.open("w", encoding="utf-8", newline="\n") as output:
                output.write(content)
        print(f"已同步 {target.name}；运行时读取 configs/config.json。")
    return list(scripts)


if __name__ == "__main__":
    generate_scripts()
