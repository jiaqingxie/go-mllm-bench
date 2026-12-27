"""Deterministic new renders from labeled states; never alter source raster images."""
import copy
from PIL import Image, ImageDraw, ImageFont
from sgfmill import sgf, sgf_moves
from go_mllm_bench.rules_v02 import COLUMNS
from go_mllm_bench.metrics import normalize_move


def point_transform(row, col, symmetry):
    if symmetry not in range(8): raise ValueError('D4 index')
    for _ in range(symmetry//2): row,col=col,18-row
    if symmetry%2: col=18-col
    return row,col


def move_transform(move, symmetry):
    move=normalize_move(move)
    if move is None: raise ValueError('Invalid coordinate')
    if move=='PASS': return move
    row,col=point_transform(19-int(move[1:]),COLUMNS.index(move[0]),symmetry)
    return COLUMNS[col]+str(19-row)


def board_transform(board, symmetry):
    out=[['.']*19 for _ in range(19)]
    for row in range(19):
        for col in range(19):
            r,c=point_transform(row,col,symmetry); out[r][c]=board[row][col]
    return [''.join(row) for row in out]


def record_transform(record, symmetry):
    result=copy.deepcopy(record); result['board']=board_transform(record['board'],symmetry)
    for field in ('last_move','human_next_move'):
        if result.get(field): result[field]=move_transform(result[field],symmetry)
    for field in ('legal_moves','superko_forbidden_moves'):
        result[field]=[move_transform(m,symmetry) for m in record[field]]
    result['target']['best_move']=move_transform(record['target']['best_move'],symmetry)
    result['target']['top_moves']=[move_transform(m,symmetry) for m in record['target']['top_moves']]
    game=sgf.Sgf_game.from_string(record['clean_sgf']); _,moves=sgf_moves.get_setup_and_moves(game)
    new=sgf.Sgf_game(19); new.get_root().set('KM',record['komi']); new.get_root().set('RU',record['rules'])
    for color,point in moves:
        transformed=None
        if point is not None:
            r,c=point_transform(18-point[0],point[1],symmetry); transformed=(18-r,c)
        new.extend_main_sequence().set_move(color,transformed)
    result['clean_sgf']=new.serialise().decode('ascii')
    return result


def render_board(board, path, *, size=768, style='wood', last_move=None):
    """New deterministic labeled diagram, coordinates stay upright in every D4 render."""
    if size not in (384,768,1024) or style not in ('wood','mono'): raise ValueError('Unfrozen render config')
    bg=(226,187,112) if style=='wood' else (220,220,220)
    image=Image.new('RGB',(size,size),bg); draw=ImageDraw.Draw(image)
    margin=size*.075; step=(size-2*margin)/18; radius=step*.44
    font=ImageFont.load_default(size=max(10,int(size*.018)))
    for i in range(19):
        v=margin+i*step
        draw.line((margin,v,size-margin,v),fill=(70,60,45),width=max(1,size//512))
        draw.line((v,margin,v,size-margin),fill=(70,60,45),width=max(1,size//512))
        draw.text((v,margin*.40),COLUMNS[i],font=font,fill='black',anchor='mm')
        draw.text((margin*.40,v),str(19-i),font=font,fill='black',anchor='mm')
    for r in (3,9,15):
        for c in (3,9,15):
            x,y=margin+c*step,margin+r*step; dot=step*.10
            draw.ellipse((x-dot,y-dot,x+dot,y+dot),fill=(40,35,30))
    for r,row in enumerate(board):
        for c,value in enumerate(row):
            if value=='.': continue
            x,y=margin+c*step,margin+r*step
            fill=(20,20,20) if value=='B' else (248,248,248)
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=fill,outline=(45,45,45),width=max(1,size//384))
    if last_move and last_move!='PASS':
        r,c=19-int(last_move[1:]),COLUMNS.index(last_move[0]); x,y=margin+c*step,margin+r*step
        rad=radius*.48
        draw.rectangle((x-rad,y-rad,x+rad,y+rad),outline=(230,30,30),width=max(2,size//256))
    image.save(path)
    return {'size':size,'style':style,'margin':margin,'step':step,'marker':'red hollow square; source marking may differ'}


def audit_render(board, path):
    with Image.open(path) as image:
        size=image.width; assert image.height==size
        margin=size*.075; step=(size-2*margin)/18
        for r,row in enumerate(board):
            for c,value in enumerate(row):
                x,y=round(margin+c*step),round(margin+r*step)
                pixel=image.getpixel((x,y))
                if value=='B': assert pixel==(20,20,20), (r,c,pixel)
                elif value=='W': assert pixel==(248,248,248), (r,c,pixel)
                else:
                    # Empty star/grid centers are dark; a point off both lines must be background.
                    pixel=image.getpixel((round(x+step*.22),round(y+step*.22)))
                    assert pixel in ((226,187,112),(220,220,220)),(r,c,pixel)
    return True
