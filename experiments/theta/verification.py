"""Independent symbolic checks. No model, THETA, sampling or model judging here."""
import re,unicodedata,math
from fractions import Fraction

def normalize(value):
    value=unicodedata.normalize('NFC',value).replace('İ','i').replace('I','ı').casefold()
    return ' '.join(re.sub(r'[^\w\s<>]',' ',value).split())

def oracle(task):
    if task['kind']=='physics_hypothesis':
        law=task['law'];factor=Fraction(task['factor'])
        ratio={'direct':lambda:factor,'inverse':lambda:1/factor,'sqrt':lambda:Fraction(math.isqrt(factor.numerator),math.isqrt(factor.denominator))}[law]()
        return {'direction':'up' if ratio>1 else ('down' if ratio<1 else 'same'),'ratio':str(ratio),
                'meaning':'conditional consistency with the stated physical idealization, not a new empirical discovery'}
    if task['kind']=='symbolic_composition':
        edges=task['greater_edges'];query=task['query']
        def reachable(a,b):
            visited=set();front=[a]
            while front:
                x=front.pop()
                if x==b:return True
                if x not in visited:visited.add(x);front.extend(v for u,v in edges if u==x)
            return False
        if reachable(query[0],query[1]):value=query[0]+'>'+query[1]
        elif reachable(query[1],query[0]):value=query[0]+'<'+query[1]
        else:value='unknown'
        return {'relation':value,'meaning':'logical implication of author-specified premises only'}
    return {'answer':task['reference'],'meaning':'match to independently held source answer; not an empirical fact-check'}

def verify(task,answer):
    truth=oracle(task);value=normalize(answer)
    if not value:return {'status':'no_hypothesis','supported':False,'oracle':truth}
    if task['kind']=='physics_hypothesis':
        # Require a bound subject and an unambiguous directional assertion.
        # Loose keyword hits or arbitrary fluent prose are never called verified.
        aliases=task['subject_aliases']
        direction_patterns={'up':['artar','artacaktır','yükselir','yükselmesi beklenir','iki katına çıkar'],
          'down':['azalır','azalacaktır','düşer','yarıya iner'],'same':['değişmez','sabit kalır']}
        for subject in aliases:
            s=normalize(subject)
            for direction,endings in direction_patterns.items():
                if any(value==s+' '+normalize(end) for end in endings):
                    supported=direction==truth['direction']
                    return {'status':'conditionally_supported' if supported else 'contradicted_by_law','supported':supported,'oracle':truth}
        return {'status':'unverified_no_parseable_physical_hypothesis','supported':False,'oracle':truth}
    if task['kind']=='symbolic_composition':
        compact=answer.strip().replace(' ','').replace('Sonuç:','').replace('sonuç:','').strip('.\n')
        if not re.fullmatch(r'[A-Z][<>][A-Z]',compact):return {'status':'unparsed_relation','supported':False,'oracle':truth}
        ok=compact==truth['relation']
        return {'status':'entailed' if ok else 'not_entailed','supported':ok,'oracle':truth}
    ok=normalize(task['reference'])==value
    return {'status':'source_exact_match' if ok else 'source_answer_not_matched','supported':ok,'oracle':truth}
