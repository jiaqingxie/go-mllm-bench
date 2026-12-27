"""Controlled marker rendering and strict detection/localization scoring."""
import json,re
from PIL import Image,ImageDraw,ImageChops
from experiments.board_variants import render_board,audit_render
from go_mllm_bench.rules_v02 import COLUMNS
PROMPT='Inspect only the supplied 19x19 Go board image. Is there a colored last-move marker? Return exactly {"marker_present":true,"coordinate":"D4"} with its coordinate if present, or {"marker_present":false,"coordinate":null} if absent. Columns A-T skip I, rows 1-19 increase from bottom to top. A marker can be a dot, square, or triangle. Do not infer the last move from stone configuration. No explanation.'
STYLES=('none','red_dot','red_square','red_triangle')
def render(ref,path,style):
    assert style in STYLES
    render_board(ref['board'],path,last_move=None);audit_render(ref['board'],path)
    if style=='none':return
    m=ref['last_move'];assert m!='PASS'
    row,col=19-int(m[1:]),COLUMNS.index(m[0]);assert ref['board'][row][col] in 'BW'
    with Image.open(path) as raw:image=raw.copy()
    before=image.copy();draw=ImageDraw.Draw(image)
    size=image.width;step=size*.85/18;x=size*.075+col*step;y=size*.075+row*step;r=step*.44*.48;color=(230,30,30)
    if style=='red_dot':draw.ellipse((x-r,y-r,x+r,y+r),fill=color)
    elif style=='red_square':draw.rectangle((x-r,y-r,x+r,y+r),outline=color,width=3)
    else:draw.line([(x,y-r),(x+r,y+r),(x-r,y+r),(x,y-r)],fill=color,width=3)
    box=ImageChops.difference(before,image).getbbox();assert box and all(abs(v-target)<=r+3 for v,target in zip(box,(x,y,x,y)))
    image.save(path)
def strict_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON key')
        result[key]=value
    return result

def score(response,style,coordinate):
    try:r=json.loads(response,object_pairs_hook=strict_pairs)
    except (ValueError,TypeError):return {'valid':False,'detection':False,'joint':False,'localization':False}
    valid=isinstance(r,dict) and set(r)=={'marker_present','coordinate'} and type(r.get('marker_present')) is bool
    if valid:valid=(r['coordinate'] is None if not r['marker_present'] else isinstance(r['coordinate'],str) and bool(re.fullmatch(r'[A-HJ-T](?:[1-9]|1[0-9])',r['coordinate'])))
    present=style!='none';detect=bool(valid and r['marker_present']==present)
    localized=bool(valid and present and r['marker_present'] and r['coordinate']==coordinate)
    return {'valid':bool(valid),'detection':detect,'joint':localized if present else detect,'localization':localized}
