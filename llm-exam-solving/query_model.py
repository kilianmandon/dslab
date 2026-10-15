import base64
import os
import pypandoc
from pathlib import Path
from dotenv import load_dotenv
import openai
import rich

import pymupdf

def query_model(exam_pdf, client, model_id, out_dir, use_images=False):
    system_prompt = f"""
You are an expert student taking a university chemistry exam.
"""
#     task = f"""
# Solve the provided exam. You must attempt every question, including all calculations. Do not describe how to solve it  - solve it. Reason through the questions first, but only briefly. Afterward, give your final output containing only the answers in this form:
# 
# ## Final answers
# - 1a: ...
# - 1b: ...
# ...
# 
# This section should only contain valid markdown.
# """
    task = f"""
Solve task 1a, first example of the provided exam. You must attempt all calculations. Do not describe how to solve it  - solve it. Reason through the questions first. Afterward, give your final output containing only the answers in this form:
Note that if I did prompting wrong, maybe you don't see the image. If so tell me that instead.

## Final answers
- 1a: ...

This section should only contain valid markdown.
"""

    pdf_pages = preprocess_pdf(exam_pdf, out_dir)
    content = []
    for i, page in enumerate(pdf_pages, 1):
        content.append({"type": "text", "text": f"--- Page {i} ---\n {page['text']}"})
        with open(page['image'], 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    content.append({"type": "text", "text": f"f--- Task --- \n {task}"})


    query = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]    

    print('Starting request.')
    stream = client.chat.completions.create(
        model=model_id,
        messages=query,
        stream=True,
        reasoning_effort='low',
    )

    print('Starting to stream.')

    answer = ''

    from rich.console import Console
    console = Console()

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        thinking = getattr(delta, 'reasoning', None)
        if thinking:
            console.print(thinking, end='', style='dim', markup=False, highlight=False)
        if delta.content:
            print(delta.content, end='', flush=True)
            answer += delta.content

    with open(f'{out_dir}/solution.md', 'w') as f:
        f.write(answer)




def preprocess_pdf(pdf_path, out_dir, dpi=130):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            text = page.get_text("text", sort=True)
            img_path = out_dir / f"page_{i:03d}.png"
            page.get_pixmap(dpi=dpi).save(img_path)
            pages.append({"text": text, "image": str(img_path)})

    return pages

def build_output_pdf(out_dir):
    with open(f'{out_dir}/solution.md', 'r') as f:
        md_code = f.read()

    md_code = md_code.split('## Final answers')[-1]

    pypandoc.convert_text(
        md_code, to='pdf', format='markdown',
        outputfile=f'{out_dir}/solution.pdf',
        extra_args=['--pdf-engine=xelatex', '-V', 'geometry:margin=2cm']
    )



def main():
    load_dotenv()
    client = openai.Client(
        api_key=os.environ["SWISSAI_RESEARCH_API_KEY"],
        base_url = "https://api.swissai.svc.cscs.ch/v1"
    )
    # model_id = 'CSCS-Inference/swiss-ai/Apertus-70B-Instruct-2509'
    # model_id = 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking'
    model_id = 'CSCS-Inference/moonshotai/Kimi-K2.7-Code'
    output_dir = 'out/kimi_oc'
    query_model('exam_oc_task1a.pdf', client, model_id, output_dir, use_images=True)
    build_output_pdf(output_dir)

if __name__=='__main__':
    main()


