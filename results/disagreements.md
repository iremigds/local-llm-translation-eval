# Metric vs. Human Judgment: Disagreement Examples

Run: `llama3.2:3b` (Q4_K_M), T = 0.1, seed = 42. Scores are sentence-level (sacrebleu BLEU with `effective_order=True`, chrF, NLTK METEOR × 100).

## Type A — Good translation, metrics penalize it

| # | line_id | Source | Hypothesis | Reference | BLEU | chrF | METEOR |
|---|---|---|---|---|---|---|---|
| 1 | 2442 | Uber recently signed up as a client. | Uber son zamanlarda bir müşteri olarak kaydoldu. | Uber yakın zamanda müşteri olarak kayıt oldu. | 13.1 | 58.1 | 39.5 |
| 2 | 466 | The incident may revive questions about the safety of materials used on the exteriors of tall buildings across the world. | Olay, dünyanın dört bir yanındaki yüksek binaların dışlarındaki malzeme güvenliği konusunda soruların canlanmasına neden olabilir. | Bu olay, dünya çapındaki yüksek binaların dış kısımlarında kullanılan malzemenin güvenliği konusundaki soruları yeniden gündeme getirebilir. | 5.4 | 59.0 | 28.6 |
| 3 | 2220 | He was also banished to Malta by the British, though he escaped from there and went to Kuşadası and then to Ankara. | İngilizler tarafından da Malta'ya sürgüne gönderildi, ancak orada kaçarak Kuşadası'ya ve ardından Ankara'ya gitti. | O da İngilizler tarafından Malta'ya sürgün ediliyor, oradan kaçıp Kuşadası üzerinden Ankara'ya geliyor. | 6.7 | 57.9 | 31.8 |

**Why:**
1. Synonyms (*son zamanlarda* / *yakın zamanda*) and a spelling/phonological variant (*kaydoldu* vs. *kayıt oldu*, vowel drop + joined spelling). 0 matching 3-grams and 4-grams; BLEU survives only through smoothing. Removing the differences one by one moves BLEU from 13.1 to 54–56 and finally 100. NLTK METEOR cannot help: its synonym module (English WordNet) and stemmer (English Porter) do not work for Turkish.
2. Correct meaning, different but valid paraphrase and word order.
3. The model uses past tense, faithful to the source; the reference uses the Turkish *historical present* (*ediliyor, geliyor*). The hypothesis is arguably more faithful than the reference.

## Type B — Bad translation, metrics are too generous

| # | line_id | Source | Hypothesis | Reference | BLEU | chrF | METEOR |
|---|---|---|---|---|---|---|---|
| 4 | 2313 | Nothing they send is returning. | Her şey değişmez. | Gönderdikleri hiçbir şey geri gelmiyor. | 11.5 | 10.4 | 17.2 |
| 5 | 1297 | Neymar has signed a five-year deal, so the transfer fee could be shown as a 44.4 million-euro cost in the annual accounts for the next five years. | Neymar, bir beş yıllık anlaşma imzaladı, bu nedenle transfer bedeli, upcoming beş yıllık yılların annual hesaplarında 44.4 milyon euro maliyeti olarak gösterilebilir. | Neymar 5 yıllık bir anlaşma imzaladı, böylece transfer ücreti gelecek 5 yılın yıllık hesaplarında 44,4 milyon avroluk bir maliyet olarak gösterilebilir. | 11.0 | 58.2 | 43.1 |
| 6 | 2119 | The 110-million-year-old creature, part of the nodosaur family, first hit headlines in May and is now on view at the Royal Tyrrell Museum of Palaeontology. | 110 milyon yıllık creature, nodosaur ailesinden olan creature, Mayıs ayında basında yer aldı ve şimdi Royal Tyrrell Müzesi'ndeki Paleontoloji Müzesi'nde sergilenmektedir. | 110 milyon yaşındaki nodozor ailesinden olan yaratık ilk kez Mayıs'ta manşetlere çıktı ve şu anda Royal Tyrrell Paleontoloji Müzesi'nde sergileniyor. | 6.7 | 54.9 | 41.9 |

**Why:**
4. Meaning is completely wrong, yet BLEU (11.5) is **higher** than the correct translations #2 (5.4) and #3 (6.7): one shared word (*şey*) in a short sentence plus smoothing. chrF (10.4) correctly rejects it.
5. Untranslated English words (*upcoming, annual*) and a broken phrase (*beş yıllık yılların*), but BLEU is twice that of correct #2: names, numbers and frequent words (*Neymar, transfer, 44.4, imzaladı*) supply n-gram matches.
6. *creature* left untranslated and repeated, "Müzesi" duplicated; chrF and METEOR still rate it like the correct #3.

## Takeaway
Surface-overlap metrics measure similarity to **one** reference, not translation quality. With Turkish morphology and a single reference, valid variation is penalized, while errors that keep frequent words, names and numbers are rewarded.
