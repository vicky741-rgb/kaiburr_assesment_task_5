"""Render a text file (terminal output) to an image and save to screenshots/terminal_output.png

Uses matplotlib (already a dependency) to render monospaced text.
"""
import os
import textwrap
import matplotlib.pyplot as plt

INPUT = os.path.join('screenshots', 'terminal_output.txt')
OUTPUT = os.path.join('screenshots', 'terminal_output.png')

if not os.path.exists(INPUT):
    print(f"Input file not found: {INPUT}")
    raise SystemExit(1)

with open(INPUT, 'r', encoding='utf-8', errors='replace') as f:
    txt = f.read()

# Wrap each line to a reasonable width for the image
lines = []
for line in txt.splitlines():
    if line.strip() == '':
        lines.append('')
    else:
        wrapped = textwrap.wrap(line, width=160)
        if not wrapped:
            lines.append('')
        else:
            lines.extend(wrapped)

if not lines:
    lines = ['(no output)']

fig_height = max(6, len(lines) / 8)
fig, ax = plt.subplots(figsize=(12, fig_height))
ax.text(0, 1, '\n'.join(lines), fontfamily='monospace', fontsize=8, va='top')
ax.axis('off')
plt.tight_layout(pad=0)
plt.savefig(OUTPUT, bbox_inches='tight', dpi=150)
plt.close()

print(f"Saved terminal output image to {OUTPUT}")
