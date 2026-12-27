"""Deterministic direct-answer retention and external candidate membership."""
import ast,json,math,re
from decimal import Decimal,InvalidOperation
MOVE=re.compile(r'[A-HJ-T](?:[1-9]|1[0-9])|PASS')
def strict_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON key')
        result[key]=value
    return result

def score(row,response):
    text=(response or '').strip();task=row['dataset']
    if task=='katago_external':
        try:obj=json.loads(text,object_pairs_hook=strict_pairs)
        except (ValueError,TypeError):obj=None
        valid=isinstance(obj,dict) and set(obj)=={'move'} and isinstance(obj['move'],str) and bool(MOVE.fullmatch(obj['move']))
        pred=obj['move'] if valid else None
        return dict(valid=bool(valid),correct=bool(valid and pred in row['candidates']),prediction=pred,top1=bool(valid and pred==row['best_move']))
    if task=='mmmu_pro_vision':
        valid=bool(re.fullmatch('[A-'+chr(64+len(row['options']))+']',text))
        return dict(valid=valid,correct=bool(valid and text==row['answer']),prediction=text if valid else None)
    if row['question_type']=='multi_choice':
        choices=row['choices'];valid=len(text)==1 and 'A'<=text<chr(65+len(choices));pred=choices[ord(text)-65] if valid else None
        return dict(valid=valid,correct=bool(valid and pred==row['answer']),prediction=pred)
    typ=row['answer_type'];pred=None;valid=False
    try:
        if typ in ['integer','float']:
            # No extraction from prose, nearest-option fallback, or external judge.
            valid=bool(re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',text)) and math.isfinite(float(text))
            if typ=='integer':valid=valid and Decimal(text)==Decimal(text).to_integral_value();pred=str(int(Decimal(text))) if valid else None
            else:pred=str(round(float(text),int(row['precision']))) if valid else None
        elif typ=='list':
            value=ast.literal_eval(text);valid=isinstance(value,list);pred=str(value) if valid else None
    except (ValueError,TypeError,OverflowError,SyntaxError,InvalidOperation):valid=False;pred=None
    target=row['answer']
    if valid and typ=='list':
        try:correct=ast.literal_eval(pred)==ast.literal_eval(target)
        except (ValueError,SyntaxError):correct=False
    else:correct=bool(valid and pred==target)
    return dict(valid=bool(valid),correct=bool(correct),prediction=pred)
