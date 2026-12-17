"""Local evidence extractor for Cell_NoFake. Intermediate files are for review only."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

IMG = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp'}


def docx_pages(path, index, tmp, photos, notes):
    from docx import Document
    from docx.text.paragraph import Paragraph
    from docx.oxml.ns import qn
    doc = Document(path)
    rows = []
    n, t = 0, 0
    label = f'{index}·{path.name}'
    for item in doc.iter_inner_content():
        if isinstance(item, Paragraph):
            n += 1
            rows.append(f'段落{n}　{item.text}')
        else:
            t += 1
            for i, row in enumerate(item.rows, 1):
                rows.append(f'表格{t}行{i}　'+' | '.join(cell.text for cell in row.cells))
    for i, part in enumerate(doc.element.body.iter(qn('a:blip')),1):
        rid = part.get(qn('r:embed'))
        if not rid or rid not in doc.part.related_parts:
            notes.append(f'{label} 图像{i} 为链接或缺失。')
            continue
        media = doc.part.related_parts[rid]
        ext = Path(str(media.partname)).suffix.lower()
        if ext not in IMG:
            notes.append(f'{label} 图像{i} 无法按位图比对，需查版面。')
            continue
        p = tmp/f'{index}·{path.stem[:42]}·文内图像{i}{ext}'
        p.write_bytes(media.blob)
        photos.append(str(p))
    notes.append(f'{label} 按正文段落与表格顺序提取，浮动文本、公式、页眉、尾注与修订需对照原件。')
    return [(label,'\n'.join(rows))]


def extract(path, index, tmp, photos, notes):
    ext = path.suffix.lower()
    label = f'{index}·{path.name}'
    if not path.is_file():
        raise FileNotFoundError(path.name)
    if ext in IMG:
        photos.append(str(path))
        return []
    if ext=='.docx':
        return docx_pages(path,index,tmp,photos,notes)
    if ext=='.pdf':
        import pymupdf
        pages = []
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise ValueError('文件有密码')
            for page in doc:
                where = label+f' 第{page.number+1}页'
                try:
                    text = page.get_text('text', sort=True)
                except Exception:
                    notes.append(f'{where} 文本提取失败。')
                    continue
                if len(text.strip())<40:
                    notes.append(f'{where} 文本稀少，请查看原版面。')
                if text.strip():
                    pages.append((where,text))
        photos.append(str(path))
        return pages
    if ext not in {'.txt','.md','.csv','.tsv'}:
        raise ValueError(f'此格式需另行解析 {ext}')
    try:
        content = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:
        content = path.read_text(encoding='gb18030')
    return [(label,content)]


def scan(paths, folder, text='', online=False, images=True):
    from refs_local import scan_refs
    counts, candidates, notes, groups, photos = Counter(), [], [], [], []
    def add(result, prefix=''):
        counts.update(result['checked'])
        for line in result.get('notes',[]):
            notes.append(prefix+line)
        for row in result['findings']:
            encoded = row.pop('preview','')
            if encoded:
                name=f'match-{len(candidates)+1:04d}.jpg'
                (folder/name).write_bytes(base64.b64decode(encoded.split(',',1)[1]))
                row['preview_file']=name
            candidates.append(row)
    with tempfile.TemporaryDirectory() as td:
        for i,p in enumerate(dict.fromkeys(Path(p).resolve() for p in paths),1):
            try:
                chunks=extract(p,i,Path(td),photos,notes)
                if chunks:
                    groups.append(chunks)
            except Exception as exc:
                notes.append(f'{i}·{p.name} 未读取，需另查。{exc}')
        if text.strip():
            groups.append([('输入文本',text)])
        pages=[row for grp in groups for row in grp]
        with (folder/'pages.jsonl').open('w',encoding='utf-8') as stream:
            for where,content in pages:
                stream.write(json.dumps(dict(where=where,text=content),ensure_ascii=False)+'\n')
        if pages:
            try:
                from numeric_local import scan_stats
                for where,content in pages:
                    add(scan_stats(content,where),where+'　')
            except Exception as exc:
                notes.append(f'数字核对未全部完成。{exc}')
            try:
                from overlap import reuse
                add(reuse(groups))
            except Exception as exc:
                notes.append(f'文字比对未全部完成。{exc}')
        else:
            notes.append('没有取得文字，统计、文本、题录未核查。')
        if images and photos:
            try:
                from images_local import scan_images
                res=scan_images(photos)
                res['checked']={'images':res['checked']}
                add(res)
            except Exception as exc:
                notes.append(f'图像比对未完成。{exc}')
        elif photos:
            notes.append('本次暂未比对图像。')
        found=scan_refs(pages,online=online)
        add(found)
    return dict(checked=dict(counts),text_blocks=len(pages),findings=candidates,
                notes=list(dict.fromkeys(notes)),records=found['records'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='*')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stdin',action='store_true')
    parser.add_argument('--online',action='store_true',help='Send DOI candidates only to Crossref')
    parser.add_argument('--no-images',action='store_true')
    opt=parser.parse_args()
    body=sys.stdin.buffer.read().decode('utf-8-sig') if opt.stdin else ''
    if not opt.inputs and not body.strip():
        parser.error('缺少待查材料。')
    opt.out.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='anti-',dir=opt.out.resolve()))
    raw=scan(opt.inputs,folder,body,online=opt.online,images=not opt.no_images)
    file=folder/'evidence.json'
    file.write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
    print(file)


if __name__=='__main__':
    main()
