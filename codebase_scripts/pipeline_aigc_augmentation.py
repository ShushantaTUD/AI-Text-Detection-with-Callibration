"""
AIGCTrustDetect @ COLING 2027, Shared Task 1: training on augmented data
========================================================================
Same data, features, models and evaluation as pipeline_aigc_data.py (imported from
there), but the training texts are augmented with 11 evasion techniques:

  Article Deletion, Homoglyph, Number Swap, Paraphrase, Synonym Swap, Misspelling,
  Whitespace Addition, Upper-Lower Swap, Zero-Width Space, Insert Paragraphs,
  Alternative Spelling

What it does
  1. Loads train.json and logs the original data size
  2. Adds augmented copies of every group and logs the data size after augmentation
  3. Trains every model twice: on the original and on the augmented training texts
  4. Compares both on clean validation texts and on validation texts attacked with
     each technique
  5. Runs the unseen-language test, plots, SHAP and prediction.json as before,
     using the models trained on augmented data

How the augmentation works
  - Each group gets --copies augmented copies, each with a different, randomly
    chosen technique. A technique is applied to all three texts of the group, and is
    only used if it changes all three, so the classes stay exactly balanced and a
    technique can never hint at the label.
  - Augmented texts keep the label of their source text.
  - Augmented copies keep their group_id. Copies of validation groups are never used
    to train the models that are validated on those groups.
  - Not every technique exists in every language (Chinese has no articles; Chinese
    and Arabic only have upper case in embedded Latin words). Where a technique cannot
    change a text, another one is chosen.
  - Only the official training data is augmented. Test files are never augmented.
  - Paraphrase is rule-based (rewording set phrases, joining and splitting sentences).
    An LLM paraphrase of a human text would really belong to class 2 (LLM-refined),
    so it would make the labels wrong.

Usage
    python pipeline_aigc_augmentation.py
    python pipeline_aigc_augmentation.py --copies 4
    python pipeline_aigc_augmentation.py --techniques "Homoglyph" "Misspelling"
    python pipeline_aigc_augmentation.py --max-groups 1000      # quick trial run
"""

import argparse
import json
import logging
import random
import re
import unicodedata
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from pipeline_aigc_data import (
    BASE_MODELS, CJK, FUNCTION_WORDS, LABEL_NAMES, LABELS, SEED, TEST_PATH, TEXT_FIELDS,
    TRAIN_PATH, AIGCDetectionPipeline, add_ensemble, evaluate, feature_table,
    hash_ngrams, labelled_heatmap, macro_f1, make_model, section
)

OUTPUT_DIR = Path(__file__).resolve().parent / 'aigc_model_augmented'
ORIGINAL = 'Original'
log = logging.getLogger('augmentation')

# Share of the possible positions that each technique changes (at least one is changed)
RATES = {
    'Article Deletion': 0.5,
    'Homoglyph': 1.0,
    'Number Swap': 0.5,
    'Paraphrase': 1.0,
    'Synonym Swap': 0.5,
    'Misspelling': 0.1,
    'Whitespace Addition': 0.2,
    'Upper-Lower Swap': 0.05,
    'Zero-Width Space': 1.0,
    'Insert Paragraphs': 0.5,
    'Alternative Spelling': 1.0,
}


# ---------------------------------------------------------------------------
# Word lists. Words separated by "/" can replace each other. In languages with rich
# inflection these are mostly words that do not inflect, to keep sentences correct.
# ---------------------------------------------------------------------------
SYNONYMS = {
    'English': '''however/nevertheless/nonetheless, also/additionally, but/yet,
        important/crucial/significant, big/large, small/little, quickly/rapidly,
        often/frequently, many/numerous, show/demonstrate, shows/demonstrates,
        showed/demonstrated, help/assist, helps/assists, use/utilize, uses/utilizes,
        used/utilized, need/require, needs/requires, get/obtain, begin/start,
        began/started, buy/purchase, people/individuals, about/approximately,
        therefore/thus/consequently, main/primary, enough/sufficient, hard/difficult,
        nearly/almost, mostly/mainly/largely, maybe/perhaps, especially/particularly,
        while/whereas, method/technique, methods/techniques, goal/target,
        goals/targets, create/produce, creates/produces, improve/enhance,
        improves/enhances, various/several, although/though, usually/typically''',
    'French': '''cependant/toutefois/néanmoins, aussi/également, souvent/fréquemment,
        rapidement/vite, maintenant/désormais, donc/ainsi, notamment/particulièrement,
        environ/approximativement, surtout/principalement,
        parfois/quelquefois, peut-être/possiblement, seulement/uniquement,
        vraiment/réellement, puis/ensuite, enfin/finalement, presque/quasiment,
        car/parce que, beaucoup/énormément, important/essentiel,
        importante/essentielle, montre/démontre, permet/autorise''',
    'German': '''jedoch/allerdings, auch/ebenfalls, oft/häufig, schnell/rasch,
        etwa/ungefähr/circa, besonders/insbesondere, vielleicht/möglicherweise,
        nur/lediglich, immer/stets, deshalb/daher/deswegen, wichtig/bedeutsam,
        manchmal/gelegentlich, wirklich/tatsächlich, beinahe/fast, sofort/umgehend,
        zudem/außerdem/darüber hinaus, bereits/schon, meistens/meist, sehr/äußerst,
        zeigt/demonstriert, bekommt/erhält, benötigt/braucht, beginnt/startet,
        obwohl/obgleich, vollständig/komplett''',
    'Portuguese': '''porém/contudo/todavia/entretanto, também/igualmente,
        frequentemente/muitas vezes, rapidamente/depressa, agora/atualmente,
        portanto/logo, talvez/possivelmente, apenas/somente, sempre/constantemente,
        quase/praticamente, principalmente/sobretudo, depois/posteriormente,
        importante/essencial, importantes/essenciais, mostra/demonstra,
        ajuda/auxilia, usar/utilizar, começar/iniciar, conseguir/obter,
        realmente/verdadeiramente, embora/ainda que, enquanto/ao passo que''',
    'Arabic': '''لكن/غير أن, أيضا/كذلك, أيضًا/كذلك, دائما/باستمرار, دائمًا/باستمرار,
        فقط/فحسب, حيث/إذ, خاصة/لا سيما, يستخدم/يستعمل, تستخدم/تستعمل,
        استخدام/استعمال, يبدأ/يشرع, هام/مهم, هامة/مهمة, كبير/ضخم, كبيرة/ضخمة,
        سريع/عاجل, العديد من/الكثير من, يساعد/يعين, تساعد/تعين, عندما/حينما,
        بسبب/نتيجة, يظهر/يبين, تظهر/تبين, ربما/لعل, جديد/حديث, جديدة/حديثة''',
    'Chinese': '''但是/然而/不过, 因此/所以, 重要/关键, 非常/十分/极其, 经常/常常/时常,
        同时/与此同时, 可能/或许, 使用/运用, 帮助/协助, 提高/提升, 开始/着手, 特别/尤其,
        大约/大概, 立刻/立即/马上, 如果/假如/倘若, 虽然/尽管, 并且/而且, 方法/办法,
        许多/很多, 显示/表明, 目前/当前, 逐渐/逐步, 由于/因为, 需要/须要, 完全/彻底,
        迅速/快速, 获得/取得, 美丽/漂亮, 继续/持续''',
}

# Multi-word phrases for the rule-based paraphrase
PHRASES = {
    'English': '''in order to/so as to, as well as/along with, due to/because of,
        such as/for example, a lot of/plenty of, in addition/on top of that,
        for example/for instance, as a result/for this reason,
        according to/as stated by,
        in contrast/on the other hand, a number of/several,
        in recent years/over the past few years,
        at the same time/simultaneously, in terms of/with regard to,
        it is important to/it is essential to, is not/isn't, are not/aren't,
        do not/don't, does not/doesn't, did not/didn't, cannot/is unable to,
        in conclusion/to sum up, based on/on the basis of, focus on/concentrate on,
        in particular/above all,
        despite/in spite of, the majority of/most of''',
    'French': '''afin de/dans le but de, en raison de/à cause de, par exemple/à titre d'exemple,
        en effet/de fait, de plus/en outre, ainsi que/de même que, grâce à/au moyen de,
        en revanche/par contre, au cours de/lors de, selon/d'après,
        en particulier/tout particulièrement, il est important de/il est essentiel de,
        à la fois/en même temps, malgré/en dépit de,
        dans le cadre de/dans le contexte de, en conclusion/pour conclure,
        de nombreux/beaucoup de, de nombreuses/beaucoup de, sans doute/probablement,
        tandis que/alors que, à travers/par le biais de, c'est-à-dire/autrement dit''',
    'German': '''zum Beispiel/beispielsweise, in der Regel/normalerweise,
        darüber hinaus/des Weiteren, vor allem/in erster Linie,
        im Gegensatz zu/anders als, unter anderem/neben anderem,
        zur Verfügung stehen/verfügbar sein, in den letzten Jahren/in jüngster Zeit,
        im Allgemeinen/generell, aus diesem Grund/deshalb,
        zusammenfassend/insgesamt, zur gleichen Zeit/gleichzeitig,
        im Hinblick auf/in Bezug auf, zum ersten Mal/erstmals, nach wie vor/weiterhin,
        das heißt/mit anderen Worten, laut/gemäß''',
    'Portuguese': '''por exemplo/a título de exemplo, a fim de/com o objetivo de,
        além disso/ademais, devido a/por causa de, bem como/assim como,
        no entanto/apesar disso, por meio de/através de,
        ao mesmo tempo/simultaneamente, em geral/geralmente, apesar de/não obstante,
        em relação a/no que diz respeito a, por isso/por essa razão,
        em conclusão/para concluir, é importante/é fundamental,
        em particular/em especial,
        nos últimos anos/recentemente, grande parte/boa parte, ou seja/isto é,
        uma vez que/já que, uma série de/vários''',
    'Arabic': '''بالإضافة إلى/فضلا عن, على سبيل المثال/مثلا, من أجل/بغرض, في حين/بينما,
        من خلال/عن طريق, على الرغم من/رغم, في الوقت نفسه/في الوقت ذاته, بشكل عام/عموما,
        بشكل خاص/خصوصا, أكثر من/ما يزيد على,
        في النهاية/ختاما, لا يزال/ما زال, لا تزال/ما زالت, من المهم/من الضروري,
        عدد من/مجموعة من, ومع ذلك/ورغم ذلك, كما أن/إضافة إلى أن''',
    'Chinese': '''例如/比如, 为了/旨在, 通过/借助, 根据/依据, 此外/另外, 总之/总而言之,
        以及/还有, 不仅/不但, 与此同时/同一时间, 近年来/最近几年, 一方面/从一个方面看,
        也就是说/换句话说, 除了/除去, 越来越/日益, 能够/可以, 随着/伴随, 从而/进而, 之一/其中一个, 在这种情况下/在此情形下, 因为/由于,
        尤其是/特别是,
        实际上/事实上, 进行/开展, 成为/变成''',
}

# Regional or older/newer spellings of the same word
SPELLINGS = {
    'English': '''color/colour, colors/colours, colored/coloured, favor/favour,
        favorite/favourite, favorites/favourites, behavior/behaviour,
        behaviors/behaviours, behavioral/behavioural, labor/labour, honor/honour,
        honored/honoured, neighbor/neighbour, neighbors/neighbours,
        neighborhood/neighbourhood, flavor/flavour, flavors/flavours, humor/humour,
        rumor/rumour, harbor/harbour, center/centre, centers/centres,
        centered/centred, theater/theatre, theaters/theatres, meter/metre,
        meters/metres, kilometers/kilometres, fiber/fibre, defense/defence,
        offense/offence, license/licence, analyze/analyse, analyzed/analysed,
        analyzing/analysing, traveled/travelled, traveling/travelling,
        traveler/traveller, travelers/travellers, modeling/modelling,
        modeled/modelled, canceled/cancelled, labeled/labelled, catalog/catalogue,
        dialog/dialogue, program/programme, programs/programmes, gray/grey,
        aging/ageing, toward/towards, among/amongst, while/whilst, learned/learnt,
        fulfill/fulfil, skillful/skilful, enrollment/enrolment, jewelry/jewellery,
        judgment/judgement, skeptical/sceptical, plow/plough, mom/mum,
        percent/per cent, okay/ok, artifact/artefact, artifacts/artefacts''',
    'French': '''événement/évènement, événements/évènements, réglementaire/règlementaire,
        clé/clef, clés/clefs, week-end/weekend, oignon/ognon, cuillère/cuiller''',
    'German': '''potenziell/potentiell, potenzielle/potentielle, potenziellen/potentiellen,
        Potenzial/Potential, sodass/so dass, aufgrund/auf Grund, mithilfe/mit Hilfe,
        anstelle/an Stelle, zugunsten/zu Gunsten, Foto/Photo, Fotos/Photos,
        Fotografie/Photographie, Grafik/Graphik, Fantasie/Phantasie,
        selbstständig/selbständig, essenziell/essentiell, substanziell/substantiell''',
    'Portuguese': ', '.join(f'{pair}, {pair.replace("/", "s/")}s' for pair in '''
        fato/facto contato/contacto equipe/equipa registro/registo controle/controlo
        planejamento/planeamento projeto/projecto direto/directo direta/directa
        objetivo/objectivo atividade/actividade ativo/activo ativa/activa
        aspecto/aspeto ótimo/óptimo econômico/económico econômica/económica
        acadêmico/académico acadêmica/académica gênero/género fenômeno/fenómeno
        prêmio/prémio polêmica/polémica eletrônico/electrónico eletrônica/electrónica
        autônomo/autónomo autônoma/autónoma bebê/bebé coletivo/colectivo
        coletiva/colectiva efetivo/efectivo arquiteto/arquitecto setor/sector
        '''.split())
        + ', diretor/director, diretores/directores, '
          'ação/acção, ações/acções, seleção/selecção, direção/direcção, '
          'proteção/protecção, atual/actual, atuais/actuais, atualmente/actualmente',
}


def compile_lexicon(lexicon):
    """{language: (regex that finds every listed word, {word: its alternatives})}"""
    compiled = {}
    for language, entries in lexicon.items():
        alternatives = {}
        for entry in entries.split(','):
            words = [' '.join(w.split()) for w in entry.split('/')]
            for word in words:
                known = alternatives.setdefault(word.lower(), [])
                known += [w for w in words if w != word and w not in known]
        choices = '|'.join(re.escape(w) for w in
                           sorted(alternatives, key=len, reverse=True))
        if language != 'Chinese':
            choices = rf"(?<![\w'’-])(?:{choices})(?![\w'’-])"
        compiled[language] = re.compile(choices, re.IGNORECASE), alternatives
    return compiled


SYNONYMS, PHRASES, SPELLINGS = map(compile_lexicon, (SYNONYMS, PHRASES, SPELLINGS))

ARTICLES = {
    'English': 'a an the',
    'French': 'le la les un une des',
    'German': 'der die das den dem des ein eine einen einem einer eines',
    'Portuguese': 'o a os as um uma uns umas',
    'Spanish': 'el la los las un una unos unas',
}
ARTICLES = {language: re.compile(
    rf"(?<![\w'’-])({'|'.join(words.split())})\s+(\w)", re.IGNORECASE)
    for language, words in ARTICLES.items()}
# Arabic writes its article as a prefix; words that only look prefixed are left alone
ARABIC_ARTICLE = re.compile(r'(?<!\w)(?!الذي|الذين|التي|الله|الى|الآن)ال(?=\w{3})')

# Look-alike characters: Latin -> Cyrillic, Arabic -> Persian/Urdu letters,
# Chinese -> the Kangxi radicals block, which repeats common characters
HOMOGLYPHS = dict(zip('aceijopsxyABCEHIJKMOPSTXY',
                      'асеіјорѕхуАВСЕНІЈКМОРЅТХУ'))
HOMOGLYPHS |= {'ك': 'ک', 'ي': 'ی'}
HOMOGLYPHS |= {unicodedata.normalize('NFKC', chr(c)): chr(c)
               for c in range(0x2F00, 0x2FD6)}
HOMOGLYPH_RE = re.compile('[' + ''.join(HOMOGLYPHS) + ']')

# Characters that Chinese writers often confuse
CHINESE_TYPOS = dict(zip('的地得在再做作已以像象那哪坐座即既带戴',
                         '地的的再在作做以已象像哪那座坐既即戴带'))
CHINESE_TYPO_RE = re.compile('[' + ''.join(CHINESE_TYPOS) + ']')
TRADITIONAL = str.maketrans(
    '们这个为国来时会学对说经现动过还进种从两长问关开实务业产应变体与将没样义机点认'
    '论设际济传网电车东门见语书难爱气质觉让给结统继续总达运边远连选区场报护权构标环当',
    '們這個為國來時會學對說經現動過還進種從兩長問關開實務業產應變體與將沒樣義機點認'
    '論設際濟傳網電車東門見語書難愛氣質覺讓給結統繼續總達運邊遠連選區場報護權構標環當')
ARABIC_SPELLING = [(re.compile('[أإآ]'), 'ا'), (re.compile(r'ى\b'), 'ي'),
                   (re.compile(r'ة\b'), 'ه')]
FRENCH_1990_RE = re.compile(r"\b(?!(?:mûr|sûr|dû|fût|jeûn|croît)\w*\b)\w*[îû]\w*")
ENGLISH_IZE_RE = re.compile(r'(?<=[a-z]{3})iz(?=(?:e|ed|es|er|ers|ing|ation|ations)\b)')

DIGIT_RE = re.compile(r'\d')
CASED_RE = re.compile(r'[A-Za-zÀ-ÖØ-öø-ÿ]')
LONG_WORD_RE = re.compile(rf'[^\W\d_{CJK}]{{4,}}')
BETWEEN_CHARACTERS_RE = re.compile(r'(?<=\S)(?=\S)')
SENTENCE_GAP_RE = re.compile(
    r'(?<=[.!?؟…])\s+(?=\S)|(?<=[。！？])\s*(?=[^\s”’」』）])')
FULL_STOP_RE = re.compile(r'(?<=\w)(?:\. (\w+)|。(?=\w))')
SEMICOLON_RE = re.compile(r'(?<=\w)(?:[;؛] (\w)|；(?=\w))')


# ---------------------------------------------------------------------------
# Techniques: function(text, language, rate, rng) -> changed text.
# A text comes back unchanged when the technique does not apply to it.
# ---------------------------------------------------------------------------
def substitute(pattern, replacement, text, rate, rng):
    """Replace a random share of the matches, and at least one if there are any."""
    matches = list(pattern.finditer(text))
    if not matches:
        return text
    chosen = rng.sample(matches, max(1, round(rate * len(matches))))
    parts, position = [], 0
    for match in sorted(chosen, key=lambda m: m.start()):
        new = replacement(match) if callable(replacement) else replacement
        parts += [text[position:match.start()], new]
        position = match.end()
    return ''.join(parts) + text[position:]


def swap_words(lexicon, text, language, rate, rng):
    if language not in lexicon:
        return text
    pattern, alternatives = lexicon[language]

    def replacement(match):
        old = match.group()
        new = rng.choice(alternatives[old.lower()])
        return new[0].upper() + new[1:] if old[0].isupper() else new
    return substitute(pattern, replacement, text, rate, rng)


def article_deletion(text, language, rate, rng):
    if language == 'Arabic':
        return substitute(ARABIC_ARTICLE, '', text, rate, rng)
    if language not in ARTICLES:
        return text
    return substitute(
        ARTICLES[language],
        lambda m: m[2].upper() if m[1][0].isupper() else m[2], text, rate, rng)


def homoglyph(text, language, rate, rng):
    return substitute(HOMOGLYPH_RE, lambda m: HOMOGLYPHS[m.group()], text, rate, rng)


def number_swap(text, language, rate, rng):
    def replacement(match):
        old = int(match.group())
        new = rng.choice([d for d in range(1, 10) if d != old])
        return chr(ord(match.group()) - old + new)  # stays in the same digit script
    return substitute(DIGIT_RE, replacement, text, rate, rng)


def paraphrase(text, language, rate, rng):
    """Rewords set phrases, then joins some sentences and splits others."""
    text = swap_words(PHRASES, text, language, rate, rng)
    semicolon = '؛' if language == 'Arabic' else ';'
    small_words = FUNCTION_WORDS.get(language, ())

    def join(match):
        word = match[1]
        if word is None:
            return '；'
        # Only lower-case words that are certainly not names or nouns
        word = word.lower() if word.lower() in small_words else word
        return f'{semicolon} {word}'

    def split(match):
        return '。' if match[1] is None else f'. {match[1].upper()}'

    # Decided per text, so that a join is not directly undone by a split
    if SEMICOLON_RE.search(text) and rng.random() < 0.5:
        return substitute(SEMICOLON_RE, split, text, rate, rng)
    return substitute(FULL_STOP_RE, join, text, 0.2 * rate, rng)


def synonym_swap(text, language, rate, rng):
    return swap_words(SYNONYMS, text, language, rate, rng)


def misspelling(text, language, rate, rng):
    if language == 'Chinese':
        return substitute(CHINESE_TYPO_RE, lambda m: CHINESE_TYPOS[m.group()],
                          text, rate, rng)

    def typo(match):
        word = match.group()
        i = rng.randrange(1, len(word) - 1)  # the first letter is kept
        kind = rng.choice(['swap', 'drop', 'double'])
        if kind == 'swap' and word[i] != word[i + 1]:
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        if kind == 'drop':
            return word[:i] + word[i + 1:]
        return word[:i] + word[i] + word[i:]
    return substitute(LONG_WORD_RE, typo, text, rate, rng)


def whitespace_addition(text, language, rate, rng):
    return substitute(BETWEEN_CHARACTERS_RE, ' ', text, rate, rng)


def upper_lower_swap(text, language, rate, rng):
    return substitute(CASED_RE, lambda m: m.group().swapcase(), text, rate, rng)


def zero_width_space(text, language, rate, rng):
    return substitute(BETWEEN_CHARACTERS_RE, '\u200b', text, rate, rng)


def insert_paragraphs(text, language, rate, rng):
    return substitute(SENTENCE_GAP_RE, '\n\n', text, rate, rng)


def alternative_spelling(text, language, rate, rng):
    """British/American English, 1990 French reform, Swiss German, European/Brazilian
    Portuguese, traditional Chinese characters, simplified Arabic letters."""
    text = swap_words(SPELLINGS, text, language, rate, rng)
    if language == 'English':
        text = substitute(ENGLISH_IZE_RE, 'is', text, rate, rng)
    elif language == 'French':
        text = substitute(
            FRENCH_1990_RE,
            lambda m: m.group().replace('î', 'i').replace('û', 'u'), text, rate, rng)
    elif language == 'German':
        text = text.replace('ß', 'ss')
    elif language == 'Chinese':
        text = text.translate(TRADITIONAL)
    elif language == 'Arabic':
        for pattern, new in ARABIC_SPELLING:
            text = substitute(pattern, new, text, rate, rng)
    return text


TECHNIQUES = {
    'Article Deletion': article_deletion,
    'Homoglyph': homoglyph,
    'Number Swap': number_swap,
    'Paraphrase': paraphrase,
    'Synonym Swap': synonym_swap,
    'Misspelling': misspelling,
    'Whitespace Addition': whitespace_addition,
    'Upper-Lower Swap': upper_lower_swap,
    'Zero-Width Space': zero_width_space,
    'Insert Paragraphs': insert_paragraphs,
    'Alternative Spelling': alternative_spelling,
}


def attack_group(group_id, language, texts, technique):
    """Apply one technique to all texts of a group; None if any text is unchanged."""
    changed = []
    for i, text in enumerate(texts):
        rng = random.Random(f'{SEED}|{group_id}|{i}|{technique}')  # reproducible
        new = TECHNIQUES[technique](text, language, RATES[technique], rng)
        if new == text:
            return None
        changed.append(new)
    return changed


def augment_group(group_id, language, texts, techniques, copies):
    """Up to `copies` versions of a group, each with a different random technique."""
    order = random.Random(f'{SEED}|{group_id}').sample(techniques, len(techniques))
    rows = []
    for technique in order:
        if len(rows) == copies * len(texts):
            break
        changed = attack_group(group_id, language, texts, technique)
        if changed is not None:
            rows += [{'group_id': group_id, 'language': language, 'label': label,
                      'text': text, 'technique': technique}
                     for label, text in enumerate(changed)]
    return rows


def run_parallel(function, jobs, chunk_size=200):
    """[function(*job) for job in jobs], on all cores but one."""
    chunks = [jobs[i:i + chunk_size] for i in range(0, len(jobs), chunk_size)]
    parts = joblib.Parallel(n_jobs=-2)(
        joblib.delayed(lambda chunk: [function(*job) for job in chunk])(c)
        for c in chunks)
    return [result for part in parts for result in part]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class AugmentedPipeline(AIGCDetectionPipeline):

    def __init__(self, *args, copies=2, techniques=None, attack_groups=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.copies, self.attack_groups = copies, attack_groups
        self.techniques = list(techniques or TECHNIQUES)
        log.setLevel(logging.INFO)
        log.handlers.clear()
        log.propagate = False
        for handler in (logging.StreamHandler(),
                        logging.FileHandler(self.output_dir / 'augmentation.log',
                                            mode='w', encoding='utf-8')):
            handler.setFormatter(logging.Formatter('%(asctime)s | %(message)s',
                                                   '%Y-%m-%d %H:%M:%S'))
            log.addHandler(handler)

    # -- augmentation -------------------------------------------------------
    def _log_size(self, title, df):
        labels = df['label'].value_counts().reindex(LABELS, fill_value=0)
        log.info('%s: %s texts | %s | %.1f million characters', title, f'{len(df):,}',
                 ', '.join(f'{name} {n:,}' for name, n in zip(LABEL_NAMES, labels)),
                 df['text'].str.len().sum() / 1e6)

    def _groups(self, idx):
        """(group_id, language, [human, generated, refined]) for original rows idx."""
        rows = self.df.iloc[idx].sort_values('label', kind='stable')
        return [(group_id, g['language'].iloc[0], g['text'].tolist())
                for group_id, g in rows.groupby('group_id', sort=False)]

    def augment(self):
        section('DATA AUGMENTATION')
        n_original = len(self.df)
        self.original_idx = np.arange(n_original)
        self.original_train_idx = self.train_idx
        self.df['technique'] = ORIGINAL
        log.info('Techniques: %s', ', '.join(self.techniques))
        log.info('Augmented copies per group: up to %d', self.copies)
        self._log_size('ORIGINAL data size', self.df)

        rows = run_parallel(augment_group, [
            (*group, self.techniques, self.copies)
            for group in self._groups(self.original_idx)])
        added = pd.DataFrame([row for group in rows for row in group],
                             columns=self.df.columns)
        if added.empty:
            raise SystemExit('No text could be augmented with the chosen techniques.')
        validation_groups = set(self.df['group_id'].iloc[self.val_idx])

        self.df = pd.concat([self.df, added], ignore_index=True)
        self._log_size('ADDED by augmentation', added)
        self._log_size('AUGMENTED data size', self.df)
        log.info('Growth: %s -> %s texts (%.2fx)', f'{n_original:,}',
                 f'{len(self.df):,}', len(self.df) / n_original)

        table = pd.crosstab(self.df['technique'], self.df['language'],
                            margins=True, margins_name='Total')
        order = [t for t in (ORIGINAL, *self.techniques, 'Total') if t in table.index]
        table = table.loc[order]
        table.to_csv(self.output_dir / 'augmentation_summary.csv')
        log.info('Texts per technique and detected language:\n%s', table.to_string())

        # Augmented rows of validation groups must not reach the validated models
        new_idx = np.arange(n_original, len(self.df))
        allowed = ~added['group_id'].isin(validation_groups).to_numpy()
        self.train_idx = np.random.default_rng(SEED).permutation(
            np.concatenate([self.original_train_idx, new_idx[allowed]]))
        self._log_size('TRAINING split before augmentation',
                       self.df.iloc[self.original_train_idx])
        self._log_size('TRAINING split after augmentation',
                       self.df.iloc[self.train_idx])
        self._log_size('VALIDATION split (original texts only)',
                       self.df.iloc[self.val_idx])

        log.info('Extracting features of the augmented texts...')
        texts = added['text'].tolist()
        self.X = pd.concat([self.X, feature_table(texts)], ignore_index=True)
        self.ngrams = sp.vstack([self.ngrams, hash_ngrams(texts)]).tocsr()
        self.y = self.df['label'].to_numpy()
        self._save_examples(added)
        return self

    def _save_examples(self, added):
        """One before/after pair per technique and language, to check by eye."""
        examples = added.drop_duplicates(['technique', 'language']).merge(
            self.df.iloc[self.original_idx][['group_id', 'label', 'text']],
            on=['group_id', 'label'], suffixes=('_augmented', '_original'))
        examples = examples[['technique', 'language', 'group_id', 'label',
                             'text_original', 'text_augmented']]
        examples.sort_values(['technique', 'language']).to_csv(
            self.output_dir / 'augmentation_examples.csv', index=False)

    def save_augmented_data(self):
        """Augmented groups in the format of train.json, plus the technique used."""
        added = self.df.iloc[len(self.original_idx):]
        path = self.output_dir / 'augmented_groups.json'
        with open(path, 'w', encoding='utf-8') as f:
            json.dump([
                {'group_id': group_id, 'technique': technique,
                 **dict(zip(TEXT_FIELDS, g.sort_values('label')['text']))}
                for (group_id, technique), g in added.groupby(['group_id', 'technique'])
            ], f, ensure_ascii=False)
        log.info('Augmented groups saved to: %s', path)
        return self

    # -- training -----------------------------------------------------------
    def _fit(self, name, idx):
        limit = self.svm_groups * len(LABELS)
        if name == 'SVM' and idx.max() >= len(self.original_idx) and len(idx) > limit:
            # Same number of texts as without augmentation, original and augmented mixed
            idx = np.random.default_rng(SEED).permutation(idx)[:limit]
            return make_model(name).fit(self._inputs(name)[idx], self.y[idx])
        return super()._fit(name, idx)

    def train_baseline(self):
        section('TRAINING ON ORIGINAL DATA ONLY (for comparison)')
        self.baseline_models, self.baseline_probs = {}, {}
        for name in BASE_MODELS:
            print(f'Training {name}...', flush=True)
            self.baseline_models[name], self.baseline_probs[name] = self._fit_predict(
                name, self.original_train_idx, self.val_idx)
        add_ensemble(self.baseline_probs)
        return self

    def train_models(self):
        print('\nNow training on ORIGINAL + AUGMENTED data')
        return super().train_models()

    def evaluate_unseen_languages(self):
        section('UNSEEN-LANGUAGE TEST (train on augmented data without a language, '
                'test on its original texts)')
        languages = self.df['language'].to_numpy()
        rows = {}
        for lang in self.languages:
            print(f'Holding out {lang}...', flush=True)
            train_idx = np.flatnonzero(languages != lang)
            eval_idx = self.original_idx[languages[self.original_idx] == lang]
            probs = add_ensemble({
                name: self._fit_predict(name, train_idx, eval_idx)[1]
                for name in BASE_MODELS})
            rows[lang] = {m: macro_f1(self.y[eval_idx], p.argmax(1))
                          for m, p in probs.items()}
        self.unseen_df = pd.DataFrame(rows)
        self.results_df.insert(2, 'Unseen-language Macro-F1',
                               self.results_df['Model'].map(self.unseen_df.mean(axis=1)))
        return self

    # -- original vs. augmented training ------------------------------------
    def compare_training_data(self):
        section('ORIGINAL VS. AUGMENTED TRAINING DATA')
        y = self.y[self.val_idx]
        clean = pd.DataFrame([
            {'Model': model, 'Training data': data, **evaluate(y, probs[model])}
            for model in self.probs
            for data, probs in (('Original', self.baseline_probs),
                                ('Augmented', self.probs))])
        clean.to_csv(self.output_dir / 'clean_validation_comparison.csv', index=False)
        print('Clean validation texts')
        print(clean.set_index(['Model', 'Training data'])[
            ['Macro-F1', 'Accuracy', 'FPR', 'FNR', 'ECE', 'Brier', 'NLL']
        ].to_string(float_format='{:.4f}'.format))

        # Attack the same validation groups with every technique
        val_df = self.df.iloc[self.val_idx]
        position = {key: i for i, key in enumerate(zip(val_df['group_id'],
                                                       val_df['label']))}
        groups = self._groups(self.val_idx)[:self.attack_groups]
        rows = []
        for technique in self.techniques:
            attacked = run_parallel(attack_group, [(*g, technique) for g in groups])
            kept = [(g[0], texts) for g, texts in zip(groups, attacked) if texts]
            if not kept:
                log.info('%s changed no validation group and is skipped', technique)
                continue
            where = np.array([position[group_id, label]
                              for group_id, _ in kept for label in LABELS])
            texts = [text for _, group in kept for text in group]
            X = {'features': feature_table(texts)[self.FEATURES].to_numpy(),
                 'ngrams': hash_ngrams(texts)}
            for data, models, clean_probs in (
                    ('Original', self.baseline_models, self.baseline_probs),
                    ('Augmented', self.models, self.probs)):
                probs = add_ensemble({
                    name: model.predict_proba(
                        X['ngrams' if name == 'Char n-gram' else 'features'])
                    for name, model in models.items()})
                rows += [{'Technique': technique, 'Model': name, 'Training data': data,
                          'Texts': len(texts),
                          'Macro-F1 same texts, not attacked': macro_f1(
                              y[where], clean_probs[name][where].argmax(1)),
                          'Macro-F1 attacked': macro_f1(y[where], p.argmax(1))}
                         for name, p in probs.items()]
        self.robustness_df = pd.DataFrame(rows)
        self.robustness_df.to_csv(self.output_dir / 'robustness_results.csv',
                                  index=False)
        self._plot_robustness()
        return self

    def _plot_robustness(self):
        fig, axes = plt.subplots(1, 2, figsize=(19, 7.5))
        for ax, data in zip(axes, ('Original', 'Augmented')):
            table = self.robustness_df[
                self.robustness_df['Training data'] == data
            ].pivot(index='Technique', columns='Model', values='Macro-F1 attacked')
            table = table.loc[[t for t in self.techniques if t in table.index],
                              list(self.probs)]
            table.loc['Average'] = table.mean()
            print(f'\nMacro-F1 on attacked validation texts, trained on {data.lower()} '
                  f'data')
            print(table.to_string(float_format='{:.3f}'.format))
            values = table.to_numpy()
            labelled_heatmap(ax, values, [[f'{v:.2f}' for v in r] for r in values],
                             table.columns, table.index)
            ax.set(title=f'Trained on {data.lower()} data', xlabel='', ylabel='')
            ax.tick_params(axis='y', rotation=0)
            ax.tick_params(axis='x', rotation=20)
        fig.suptitle('Macro-F1 on validation texts attacked with each technique '
                     '(random guessing is about 0.33)', fontweight='bold')
        fig.tight_layout()
        fig.savefig(self.output_dir / 'robustness_results.png')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--train', default=TRAIN_PATH)
    parser.add_argument('--test', default=TEST_PATH)
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--copies', type=int, default=2,
                        help='augmented copies per group, each with another technique')
    parser.add_argument('--techniques', nargs='+', choices=list(TECHNIQUES),
                        metavar='NAME', help='use only these techniques')
    parser.add_argument('--attack-groups', type=int, default=1000,
                        help='validation groups attacked in the robustness test')
    parser.add_argument('--save-augmented', action='store_true',
                        help='also save all augmented texts as JSON (large)')
    parser.add_argument('--max-groups', type=int, help='use a random subset of groups')
    parser.add_argument('--svm-groups', type=int, default=4000,
                        help='limits SVM training to 3 x this many texts')
    parser.add_argument('--skip-unseen-language', action='store_true',
                        help='skip the slower leave-one-language-out evaluation')
    parser.add_argument('--submit-model', default='auto',
                        choices=['auto', *BASE_MODELS, 'Ensemble'])
    args = parser.parse_args()
    if args.copies < 1:
        parser.error('--copies must be at least 1')

    pipeline = AugmentedPipeline(
        args.train, args.test, args.output_dir, args.max_groups, args.svm_groups,
        copies=args.copies, techniques=args.techniques, attack_groups=args.attack_groups)
    # Feature statistics describe the official training data, so they come first
    pipeline.load_data().save_feature_statistics().augment()
    if args.save_augmented:
        pipeline.save_augmented_data()
    pipeline.train_baseline().train_models().compare_training_data()
    if not args.skip_unseen_language:
        pipeline.evaluate_unseen_languages()
    pipeline.save_results().plot_confusion_matrices().plot_xgboost_importance()
    pipeline.shap_analysis().write_submission(args.submit_model)


if __name__ == '__main__':
    main()
