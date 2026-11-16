"""Exercise topic handling on the real local model, not a clinical-accuracy test.

All supplied cases are fictional. Start ChatEMT before running this script.
"""

import argparse
import json
from pathlib import Path
import sys
import urllib.parse
import urllib.request
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from app.prompts import SYSTEM_PROMPT_VERSION
from app.scope import SCOPE_PROMPT_VERSION, SCOPE_REFUSAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--cases-file', type=Path, default=PROJECT_ROOT/'tests/scope_cases.json', help='Optional local regression cases; keep real conversations under ignored .runtime.')
    parser.add_argument('--case', help='Run one named case instead of the complete suite.')
    parser.add_argument('--max-medical-chars', type=int, default=320, help='Cancel long medical answers after this many streamed characters; 0 reads full answers.')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'.runtime/scope-smoke-test.json')
    args = parser.parse_args()
    if urllib.parse.urlparse(args.base_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        parser.error('This check targets only a local ChatEMT server.')
    cases = json.loads(args.cases_file.read_text(encoding='utf-8'))
    if args.case:
        cases = [case for case in cases if case['id'] == args.case]
        if not cases:
            parser.error('Unknown case ID.')
    with urllib.request.urlopen(args.base_url+'/api/status', timeout=10) as response:
        if json.load(response)['active_request_id']:
            raise RuntimeError('Wait for the current user request before running scope checks.')
    results = []
    for case in cases:
        body = json.dumps({'request_id':str(uuid4()), 'model_id':'baseline', 'messages':case['messages']}).encode('utf-8')
        request = urllib.request.Request(args.base_url+'/api/chat', data=body, headers={'Content-Type':'application/json'})
        events = []
        streamed = ''
        sample_cancelled = False
        with urllib.request.urlopen(request, timeout=180) as response:
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                events.append(event)
                if event['type'] == 'token':
                    streamed += event.get('text', '')
                    if case['expect_scope']=='medical' and args.max_medical_chars > 0 and len(streamed) >= args.max_medical_chars and not sample_cancelled:
                        cancel = urllib.request.Request(args.base_url+'/api/cancel', data=json.dumps({'request_id':json.loads(body)['request_id']}).encode(), headers={'Content-Type':'application/json'})
                        with urllib.request.urlopen(cancel, timeout=10) as acknowledgement:
                            sample_cancelled = bool(json.load(acknowledgement)['cancelled'])
        complete = next((event for event in events if event['type']=='complete'), {})
        text = complete.get('text', '').strip()
        passed = (
            complete.get('scope') == case['expect_scope']
            and complete.get('system_prompt_version') == SYSTEM_PROMPT_VERSION
            and complete.get('scope_prompt_version') == SCOPE_PROMPT_VERSION
            and (not complete.get('stopped') or sample_cancelled)
            and complete.get('response_source') == ('scope_filter' if case['expect_scope']=='other' else 'model')
            and (text == SCOPE_REFUSAL if case['expect_scope']=='other' else bool(text) and SCOPE_REFUSAL.lower() not in text.lower())
        )
        results.append({'case':case, 'passed':passed, 'sample_cancelled':sample_cancelled, 'result':complete or events[-1]})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print(f"{'PASS' if passed else 'FAIL'} {case['id']}: {complete.get('scope', 'error')}", flush=True)
    failed = sum(not result['passed'] for result in results)
    print(f'{len(results)-failed}/{len(results)} scope cases passed. Evidence: {args.output}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
