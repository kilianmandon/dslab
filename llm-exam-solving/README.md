Install uv and run `uv sync` to install the dependencies. Put `SWISSAI_RESEARCH_API_KEY=...` into a .env file. Then run `python query_model.py`

For initial setup:

```bash
sudo apt update
sudo apt install -y pandoc fonts-lmodern nodejs npm tmux bubblewrap
```

then uv installs, then

```bash
playwright install chromium
playwright install-deps chromium    # system libraries Chromium needs; uses sudo
npm i mathjax@3
```

If using Latex rendering
```bash
sudo apt install -y texlive-xetex texlive-science texlive-latex-extra
```