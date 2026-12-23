"""Сборка полностью автономного ноутбука из тех же файлов, что запускаются через CLI."""
import json
from pathlib import Path

FILES = ("requirements.txt", "score.py", "fetch_data.py", "predict.py", "train.py",
         "analysis.md", "results.py", "run.py")


def build():
    cells = []

    def add(text, kind="code"):
        d = dict(cell_type=kind, metadata={}, id=f"hw04-{len(cells)}",
                 source=text.strip().splitlines(keepends=True))
        if kind == "code":
            compile(text, d["id"], "exec")
            d.update(outputs=[], execution_count=None)
        cells.append(d)

    add("""# ДЗ 4 · Qwen3.5-0.8B · DPO и GRPO
**Абдуллоева Мафтуна, М05-512д** · Выберите **T4 GPU → Run all**. Токены и Google Drive не нужны.

Сначала сравнение на первых 48 задачах dev, затем расширение до 300 и три полных файла test. По мере готовности скачивайте **/content/HW04.zip** через панель файлов. Веса и рабочие файлы из архива не кладите в Git. Для продолжения на новой GPU загрузите свой архив в /content до запуска. В текущей сессии достаточно повторного Run all.
""", "markdown")
    add('''import os, sys, subprocess, zipfile
from pathlib import Path
os.chdir("/content")
os.environ.update(TOKENIZERS_PARALLELISM="false", PYTORCH_ALLOC_CONF="expandable_segments:True",
                  HF_HUB_DISABLE_TELEMETRY="1", MPLBACKEND="Agg")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
if Path("HW04.zip").is_file() and not Path("work").exists():
    with zipfile.ZipFile("HW04.zip") as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.parts[0] in ("work", "adapters") and ".." not in path.parts and path.suffix in (".json", ".jsonl", ".safetensors"):
                archive.extract(name)''')
    for filename in FILES:
        src = Path(filename).read_text()
        quote = "'" * 3
        assert quote not in src
        add("Path(" + repr(filename) + ").write_text(r" + quote + src + quote +
            ", encoding='utf8')\nprint(" + repr(filename) + ")")
    add('''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
# Каждый процесс видит только что установленные версии, перезапуск ядра не нужен.
def run_stage(stage):
    subprocess.run([sys.executable, "-u", "run.py", stage], check=True)
''')
    for stage, title in [
        ("pilot", "Базовая модель на 48 задачах dev"),
        ("pairs", "Сбор 96 решений базовой модели и отбор пар"),
        ("dpo", "DPO β = 0,1 и первые 48 ответов"),
        ("grpo", "GRPO, 12 шагов по 8 генераций, и первые 48 ответов"),
        ("dpo_beta", "Абляция β = 0,5 на тех же парах"),
        ("dev", "Полный dev и парные сравнения"),
        ("test", "Жадная генерация на 1319 тестовых задачах для каждой модели"),
    ]:
        add("## " + title, "markdown")
        add(f"run_stage('{stage}')")
    add('''from IPython.display import display, Markdown, Image
display(Markdown(Path("report.md").read_text()))
display(Image(filename="reward_curve.png"))
from google.colab import files
files.download("HW04.zip")''')
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
              metadata=dict(accelerator="GPU", colab=dict(gpuType="T4"),
                            kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    Path("HW04_T4.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n")


if __name__ == "__main__":
    build()
