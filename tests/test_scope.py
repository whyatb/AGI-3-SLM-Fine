"""Topic-check boundaries and safe handling of earlier false refusals."""

import json
import pytest

from app.scope import SCOPE_REFUSAL, constrained_scope_tokens, medical_answer_messages, medical_context, parse_scope_label, resolve_scope_label, scope_messages, scope_recheck_parts


class TokenIds(list):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        return TokenIds(value) if isinstance(key, slice) else value

    def tolist(self):
        return list(self)


def test_topic_decoder_accepts_only_complete_label_paths():
    allowed = constrained_scope_tokens([[10, 11], [20]], prompt_length=2, eos_token_id=99)
    assert allowed(0, TokenIds([1, 2])) == [10, 20]
    assert allowed(0, TokenIds([1, 2, 10])) == [11]
    assert allowed(0, TokenIds([1, 2, 10, 11])) == [99]
    assert allowed(0, TokenIds([1, 2, 20])) == [99]
    with pytest.raises(ValueError):
        allowed(0, TokenIds([1, 2, 30]))


@pytest.mark.parametrize('invalid', ['', 'unrelated', 'maybe medical', 'medical because of symptoms'])
def test_incomplete_topic_checks_do_not_silently_refuse_a_health_question(invalid):
    with pytest.raises(ValueError, match='did not complete'):
        parse_scope_label(invalid)


def test_old_refusal_is_omitted_without_losing_the_original_health_details():
    question = {'role':'user', 'content':'I have a sore throat and chills.'}
    refusal = {'role':'assistant', 'content':SCOPE_REFUSAL}
    follow_up = {'role':'user', 'content':'What should I consider?'}
    original = [question, refusal, follow_up]
    assert medical_context(original) == [question, follow_up]
    assert original == [question, refusal, follow_up]


def test_normal_medical_answers_remain_in_followup_context():
    original = [{'role':'user','content':'What is a tendon?'}, {'role':'assistant','content':'A tendon connects muscle to bone.'}]
    assert medical_context(original) == original


def test_uncertain_other_label_does_not_reject_a_possible_medical_question():
    assert resolve_scope_label('other', 0.78) == 'medical'
    assert resolve_scope_label('other', 0.999) == 'other'
    assert resolve_scope_label('medical', 0.1) == 'medical'
    with pytest.raises(ValueError):
        resolve_scope_label('', 0.999)
    with pytest.raises(ValueError):
        resolve_scope_label('other', float('nan'))


def test_scope_context_retains_user_intent_and_is_invariant_to_assistant_length():
    question = {'role':'user', 'content':'Can you explain signs of an allergic reaction?'}
    followup = {'role':'user', 'content':'Now it feels tight. Could that be related?'}
    short = [question, {'role':'assistant', 'content':'An allergic reaction can cause different symptoms.'}, followup]
    long = [question, {'role':'assistant', 'content':'An extended answer about symptoms and seeking care. ' * 80}, followup]
    assert scope_messages(short) == scope_messages(long)
    data = json.loads(scope_messages(long)[-1]['content'])
    assert data == {'earlier_user_messages':[question['content']], 'current_user_message':followup['content']}


def test_scope_context_keeps_explicit_topic_switch_as_current_request():
    messages = [{'role':'user','content':'What is a tendon?'}, {'role':'assistant','content':SCOPE_REFUSAL}, {'role':'user','content':'Now write a sorting program.'}]
    data = json.loads(scope_messages(messages)[-1]['content'])
    assert data['current_user_message'] == 'Now write a sorting program.'
    assert data['earlier_user_messages'] == ['What is a tendon?']


def test_scope_context_is_bounded_and_requires_a_user_message():
    messages = [{'role':'user','content':str(index)} for index in range(12)]
    data = json.loads(scope_messages(messages)[-1]['content'])
    assert data['earlier_user_messages'] == ['5','6','7','8','9','10']
    assert data['current_user_message'] == '11'
    with pytest.raises(ValueError):
        scope_messages([{'role':'assistant','content':'No user request.'}])


def test_answer_reminds_model_of_user_subject_without_changing_saved_messages():
    original = [{'role':'user','content':'What are allergy symptoms?'}, {'role':'assistant','content':'Symptoms vary.'}, {'role':'user','content':'Could that explain what I described?'}]
    prepared = medical_answer_messages(original)
    assert prepared[:-1] == original[:-1]
    assert 'What are allergy symptoms?' in prepared[-1]['content']
    assert prepared[-1]['content'].endswith(original[-1]['content'])
    assert original[-1]['content'] == 'Could that explain what I described?'


def test_single_turn_medical_question_is_not_wrapped_in_a_followup_reminder():
    original = [{'role':'user','content':'What is a tendon?'}]
    assert medical_answer_messages(original) == original


def test_mixed_request_rechecks_keep_the_health_question_separate():
    text = 'What is dehydration? Also name a country.'
    assert scope_recheck_parts(text) == ['What is dehydration?', 'Also name a country.']
    messages = [{'role':'user', 'content':text}]
    part = json.loads(scope_messages(messages, current_part=scope_recheck_parts(text)[0])[-1]['content'])
    assert part['current_user_message'] == 'What is dehydration?'
    assert messages[0]['content'] == text


def test_request_rechecks_are_bounded_and_single_parts_are_not_repeated():
    assert scope_recheck_parts('What is a tendon?') == []
    parts = scope_recheck_parts('One. Two. Three. Four. Five. Six.')
    assert len(parts) == 4
    assert parts[-1] == 'Four. Five. Six.'
