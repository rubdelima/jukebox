"""Verbatim evaluation text from the user's benchmark protocol."""
BASE = {
    'pt-br': 'Hoje o dia está bonito, podemos preparar um café, colocar uma música tranquila e conversar sobre os nossos planos futuros.',
    'en': 'Today is a beautiful day, we can make some coffee, play relaxing music, and talk about our plans for tomorrow.',
}
EMOTIONS = ['neutral', 'calm', 'happy', 'excited', 'sad', 'angry', 'anxious', 'surprised', 'whisper', 'sleepy', 'sarcastic', 'serious']
SCENARIOS = {
 'S01': ('Ei, está tudo bem. Não precisa resolver tudo agora. Podemos conversar um pouco e pensar nisso com mais calma.', "Hey, it's alright. You don't need to solve everything right now. We can talk and figure things out together."),
 'S02': ('Nossa, que notícia maravilhosa! Eu sabia que você conseguiria. Isso é incrível! Temos que comemorar essa conquista.', "Wow, that's wonderful news! I knew you could do it. This is amazing! We really need to celebrate."),
 'S03': ('Não acredito que você fez isso! Essa foi muito boa. Agora eu realmente preciso ouvir o resto da história.', "I can't believe you did that! That was hilarious. Now I really need to hear the rest of the story."),
 'S04': ('Ufa, finalmente terminamos. Foi um dia bem longo, mas pelo menos agora podemos descansar um pouco.', "Phew, we're finally done. It was a pretty long day, but at least now we can get some rest."),
 'S05': ('Fala baixinho, viu? Acho que tem alguém dormindo no outro quarto. Não queremos acordar ninguém.', "Keep your voice down, okay? I think someone is sleeping in the other room. We don't want to wake anyone."),
 'S06': ('Espere um segundo! Acho que alguma coisa deu errado. Precisamos verificar o que aconteceu antes de continuar.', 'Wait a second! I think something went wrong. We need to check what happened before we continue.'),
 'S07': ('Ah, claro, porque obviamente o que faltava no meu dia era mais um problema para resolver. Que maravilha.', 'Oh, of course, because obviously what I needed today was another problem to solve. How wonderful.'),
 'S08': ('Eu achei que tudo tinha dado errado. Mas espera... funcionou? Nossa, funcionou mesmo! Agora sim, conseguimos!', 'I thought everything had gone wrong. But wait... it worked? Wow, it actually worked! We finally did it!'),
 'S09': ('Hum... deixa eu pensar. Ah, já sei! Talvez a gente possa tentar fazer isso de uma maneira diferente.', 'Hmm... let me think. Oh, I know! Maybe we could try doing this in a slightly different way.'),
 'S10': ('Opa, tudo bom? Claro, posso fazer isso para você. Vou colocar uma música tranquila enquanto a gente conversa.', "Hey, how are you? Sure, I can do that for you. I'll play some relaxing music while we talk."),
}
SHORT = {
 'pt-br': ['Uhum.', 'Ah, entendi.', 'Sério?', 'Peraí.', 'Nossa!', 'Claro!', 'Prontinho.', 'Pode deixar.', 'Tô te ouvindo.', 'Opa, tudo bom?'],
 'en': ['Uh-huh.', 'Oh, I see.', 'Really?', 'Wait.', 'Wow!', 'Of course!', 'All done.', 'Sure thing.', "I'm listening.", 'Hey, how are you?'],
}
BILINGUAL = 'Hoje eu vou testar o streaming de áudio do Jukebox. Se tudo funcionar, podemos dizer: everything is working perfectly.'
EVENTS = ['laughter', 'intense_laughter', 'sigh', 'breath', 'hesitation', 'yawn', 'cough', 'whisper']


def cases(full=True):
    for language, text in BASE.items():
        yield dict(language=language, text=text, scenario_id='BASE', emotion_id='E00', condition='neutral', repeat=True)
        for i, short in enumerate(SHORT[language]):
            yield dict(language=language, text=short, scenario_id=f'S11-{i+1:02}', emotion_id='E00', condition='neutral', repeat=True)
        if not full:
            continue
        for i, emotion in enumerate(EMOTIONS[1:], 1):
            yield dict(language=language, text=text, scenario_id='BASE', emotion_id=f'E{i:02}', condition=emotion)
        for scenario, texts in SCENARIOS.items():
            # Content-only is explicit: no invented emotion control.
            case = dict(language=language, text=texts[0 if language == 'pt-br' else 1], scenario_id=scenario, emotion_id='E00', condition='neutral', mechanism='content_only')
            if scenario == 'S03':
                case['event'] = 'laughter'
                case['event_position'] = 'after_first_sentence'
            if scenario == 'S04':
                case['event'] = 'sigh'
            if scenario == 'S08':
                case['limitation'] = 'Internal emotion transition is not natively documented in selected runtimes; content-only synthesis.'
            if scenario == 'S05':
                case['condition'] = 'whisper'
                case['emotion_id'] = 'E08'
            yield case
        for event in EVENTS:
            yield dict(language=language, text=text if event == 'whisper' else '', scenario_id=f'NV-{event}', emotion_id='E00', condition='neutral', event=event)
        for speed in [0.85, 1.0, 1.15]:
            yield dict(language=language, text=text, scenario_id=f'CTRL-speed-{speed}', emotion_id='E00', condition='neutral', speed=speed)
    if full:
        yield dict(language='pt-br', text=BILINGUAL, scenario_id='S12', emotion_id='E00', condition='neutral', mechanism='content_only', bilingual=True)
