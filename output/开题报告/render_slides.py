from pathlib import Path
import pypdfium2 as pdfium
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent
pdf=pdfium.PdfDocument(str(p/'build/开题汇报.pdf'))
for start in range(0,len(pdf),6):
 canvas=Image.new('RGB',(1600,1410),'#dddddd')
 for k in range(start,min(start+6,len(pdf))):
  im=pdf[k].render(scale=2).to_pil().convert('RGB'); im.resize((800,450)).save(p/f'build/simpleplus-{k+1:02}.png')
  canvas.paste(im.resize((800,450)),((k-start)%2*800,(k-start)//2*470))
  ImageDraw.Draw(canvas).text(((k-start)%2*800+8,(k-start)//2*470+450),f'Page {k+1}',fill='black')
 canvas.save(p/f'build/simpleplus-contact-{start//6+1}.png')
print('Rendered',len(pdf),'pages')
