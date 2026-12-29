# tasks.py OUT.json LABEL : small task check against the running server (greedy): the 5 questions of tools/smoke.sh (answers kept for
# reading, 3 of them auto-checked) + 20 short problems with a verifiable answer (arithmetic, logic, Python functions run against tests).
# Appends {label: {...}} to OUT.json. Python answers run in a subprocess (python3 -I, 10 s timeout, temp dir).
import json, sys, re, os, subprocess, tempfile, urllib.request

def chat(q, n=2000):
    b = {'messages': [{'role': 'user', 'content': q}], 'temperature': 0, 'max_tokens': n, 'cache_prompt': False,
         'chat_template_kwargs': {'reasoning_effort': 'low'}}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=1800))
    m = d['choices'][0]['message']   # the model reasons first even with --reasoning off: the answer is the content after it
    return (m.get('content') or '') or '[no content] ' + (m.get('reasoning_content') or '')[-400:], d['timings']

FMT = ' Give the final answer on the last line as: ANSWER: <value>'
def ans(t):
    m = re.findall(r'ANSWER:\s*\**\s*([^\n*]+)', t)
    return m[-1].strip().rstrip('.').strip() if m else ''
def num(v):
    try: return float(v.replace(',', '').replace('$', '').split()[0])
    except Exception: return None

SMOKE = [("What is heavier, a kilogram of feathers or a kilogram of iron? Answer briefly and explain.", lambda t: 'same' in t.lower() or 'neither' in t.lower() or 'equal' in t.lower()),
         ("If I have 3 apples and eat one, then buy 5 more, how many apples do I have? Show the steps.", lambda t: '7' in t.split('\n')[-1] or ' 7 ' in t or '**7' in t),
         ("¿Cuál es la capital de Australia y por qué no es Sídney?", lambda t: 'canberra' in t.lower()),
         ("A train leaves at 14:40 and the trip takes 2 hours and 35 minutes. At what time does it arrive?", lambda t: '17:15' in t),
         ("Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.", None)]
NUM = [("What is 347 * 29?", 10063), ("What is 2**20 - 1000?", 1047576), ("What is 15% of 840?", 126),
       ("A shop sells pens at 3 for 2 euros. How many euros do 27 pens cost?", 18),
       ("What is the sum of the integers from 1 to 250?", 31375), ("How many seconds are there in 3.5 hours?", 12600),
       ("Un tren recorre 180 km en 2 horas y 15 minutos. ¿Cuál es su velocidad media en km/h?", 80),
       ("What is the remainder of 2024 divided by 37?", 26),
       ("Alice is twice as old as Bob. In 10 years the sum of their ages will be 62. How old is Alice now?", 28),
       ("A rectangle has perimeter 46 and area 120. What is the length of its longer side?", 15),
       ("If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need to make 100 widgets?", 5),
       ("How many prime numbers are there between 1 and 50?", 15)]
WORD = [("Tom is taller than Ann. Ann is taller than Joe. Who is the shortest? Answer with the name only.", 'joe'),
        ("Si hoy es miércoles, ¿qué día de la semana será dentro de 10 días? Responde solo con el día.", 'sábado'),
        ("Which word does not belong: apple, banana, carrot, cherry? Answer with the word only.", 'carrot')]
CODE = [("is_palindrome(s)", "return True if the string s is a palindrome ignoring case and non-alphanumeric characters",
         "assert is_palindrome('A man, a plan, a canal: Panama'); assert not is_palindrome('hello'); assert is_palindrome('')"),
        ("gcd(a, b)", "return the greatest common divisor of two non-negative integers without using math.gcd",
         "assert gcd(48, 18) == 6; assert gcd(0, 5) == 5; assert gcd(17, 13) == 1"),
        ("flatten(xs)", "flatten an arbitrarily nested list of integers into a flat list, preserving order",
         "assert flatten([1, [2, [3, [4]], 5]]) == [1, 2, 3, 4, 5]; assert flatten([]) == []; assert flatten([[[]]]) == []"),
        ("roman(n)", "convert an integer 1..3999 to a Roman numeral string",
         "assert roman(1994) == 'MCMXCIV'; assert roman(4) == 'IV'; assert roman(3999) == 'MMMCMXCIX'"),
        ("word_count(text)", "return a dict mapping each lowercase word to its count; words are sequences of letters a-z (split on anything else)",
         "assert word_count('The cat and the hat.') == {'the': 2, 'cat': 1, 'and': 1, 'hat': 1}; assert word_count('') == {}"),
        ("merge_intervals(iv)", "merge overlapping closed intervals given as a list of [start, end] pairs; return them sorted by start",
         "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]; assert merge_intervals([[1,4],[4,5]]) == [[1,5]]; assert merge_intervals([]) == []"),
        ("binary_search(xs, x)", "return the index of x in the sorted list xs, or -1 if it is not there",
         "assert binary_search([1,3,5,7,9], 7) == 3; assert binary_search([1,3,5], 4) == -1; assert binary_search([], 1) == -1")]

def run_code(t, tests):
    blocks = re.findall(r'```(?:python|py)?\n(.*?)```', t, re.S)
    src = '\n'.join(blocks) if blocks else t
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'a.py'); open(f, 'w').write(src + '\n\n' + tests.replace('; ', '\n') + '\nprint("OK")\n')
        try: r = subprocess.run([sys.executable, '-I', f], cwd=d, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired: return False
        return r.stdout.strip().endswith('OK')

def main():
    out, lab = sys.argv[1], sys.argv[2]
    res = {'smoke': [], 'tasks': []}
    for q, chk in SMOKE:
        t, _ = chat(q, 2000); res['smoke'].append({'q': q, 'a': t, 'ok': None if chk is None else bool(chk(t))})
    for q, v in NUM:
        t, _ = chat(q + FMT); a = ans(t); res['tasks'].append({'q': q, 'got': a, 'ok': num(a) is not None and abs(num(a) - v) < 1e-6})
    for q, v in WORD:
        t, _ = chat(q + FMT); a = ans(t) or t.strip().split('\n')[-1]; res['tasks'].append({'q': q, 'got': a, 'ok': v in a.lower()})
    for sig, desc, tests in CODE:
        q = f'Write a Python function {sig} that does the following: {desc}. Reply with only the code in one ```python block.'
        t, _ = chat(q); res['tasks'].append({'q': sig, 'got': t[-300:], 'ok': run_code(t, tests)})
    sm = sum(1 for s in res['smoke'] if s['ok']); tk = sum(1 for s in res['tasks'] if s['ok'])
    res['score'] = f'smoke {sm}/4 auto-checked, tasks {tk}/{len(res["tasks"])}'
    print(lab, res['score'], 'failed:', [s['q'][:40] for s in res['tasks'] if not s['ok']], flush=True)
    allr = json.load(open(out)) if os.path.exists(out) else {}
    allr[lab] = res; json.dump(allr, open(out, 'w'), indent=1, ensure_ascii=False)

main()
