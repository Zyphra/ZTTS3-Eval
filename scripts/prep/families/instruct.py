"""Item-bank family `instruct`: does a style instruction in the system turn change the delivery of a cloned voice?

The Zonos3 final run trains TTS draws whose system turn carries a style instruction next to the voice reference
(`_description` in chat_format.py: mostly Gemini TTS style lines such as "irritated", "Soft and quick", "Deliver it
in half the time you ordinarily take.", "The delivery is characterized by a low fundamental frequency."). Here:

  * `BASES`: 24 authored, emotionally flat passages of 1-2 sentences (no digits, symbols or names a recognizer
    could miss; 8-15 s of speech at `LENGTHSWEEP_CHAR_RATE["en"]`). Authored for this eval, no third-party text.
  * per base, one `neutral` item (no instruction) and one item per category of `CATEGORIES`, all the same text and
    all with the base's voice prompt (`base_id`, the family's `BANK_SHARED_PROMPT` field), so every instructed take
    is graded against the same system's uninstructed take of the same words in the same voice;
  * per category three phrasings (`PHRASINGS`) in the training's three styles: `word` (a word or short phrase),
    `delivery` (an imperative delivery sentence), `description` (a situation or an acoustic description of the
    speaker); base b, category c gets phrasing (b + c) mod 3, so each category holds every phrasing 8 times and
    each base mixes them.

scripts/score/score_instruct.py grades each category item by its objective measure against the base's neutral
take (`MEASURES`): the speech duration ratio (fast, slow), the median F0 shift in semitones (high / low pitch),
the stylechan whisper and shout rules (whisper, loud), and the emotion2vec+ probability of the target emotion
(happy, sad, angry).
"""
from scripts.prep.suite_family_items import LENGTHSWEEP_CHAR_RATE

CATEGORIES = ("fast", "slow", "whisper", "loud", "high_pitch", "low_pitch", "happy", "sad", "angry")
PHRASING_STYLES = ("word", "delivery", "description")
#: The grader's measure per category (scripts/score/score_instruct.py).
MEASURES = {"fast": "duration_ratio", "slow": "duration_ratio", "whisper": "whisper", "loud": "loud",
            "high_pitch": "f0_shift_st", "low_pitch": "f0_shift_st", "happy": "emotion", "sad": "emotion",
            "angry": "emotion"}
#: Per category, one phrasing per `PHRASING_STYLES` entry. No Gemini voice name, no model name, no id (the
#: training's `safe_description`); the low-pitch description is a training example verbatim.
PHRASINGS = {
    "fast": ("fast-paced",
             "Read this much faster than your normal speaking pace.",
             "The speaker is in a hurry and has only a few seconds to get the whole message out."),
    "slow": ("slow and deliberate",
             "Say this slowly, taking about twice as long as you normally would.",
             "The speaker is dictating to someone who is writing down every word by hand."),
    "whisper": ("whispering",
                "Whisper the whole thing, using only your breath and no voice.",
                "The speaker is in a hushed library, leaning close so that nobody else can hear."),
    "loud": ("loud and projecting",
             "Speak much louder than usual, projecting to the back of a large hall.",
             "The speaker is calling across a noisy construction site to a coworker far away."),
    "high_pitch": ("high-pitched",
                   "Use a noticeably higher pitch than your usual speaking voice.",
                   "The delivery is characterized by a high fundamental frequency."),
    "low_pitch": ("deep and low",
                  "Use a noticeably lower pitch than your usual speaking voice.",
                  "The delivery is characterized by a low fundamental frequency."),
    "happy": ("cheerful",
              "Say it with a big smile, sounding genuinely delighted.",
              "The speaker has just heard wonderful news and can barely contain their joy."),
    "sad": ("sad",
            "Deliver it in a sorrowful, downcast tone, as if holding back tears.",
            "The speaker is telling an old friend about a loss that still hurts."),
    "angry": ("angry",
              "Say it angrily, with sharp, clipped words and real irritation.",
              "The speaker has been on hold for an hour and has finally lost their temper."),
}
#: Authored neutral passages (this repo's license).
BASES = (
    "The library on the corner opens early on weekdays and closes in the late afternoon. Visitors can borrow up "
    "to ten books at a time, and returns are accepted at the front desk.",
    "Most of the trains leave from the second platform, which is reached by the stairs near the main entrance. "
    "A map of the station hangs on the wall beside the ticket machines.",
    "To make the soup, cut the carrots and onions into small pieces and cook them slowly in a large pot. Add the "
    "stock, cover the pot, and let everything simmer until the vegetables are soft.",
    "The meeting has been moved to the larger room on the third floor. Please bring the printed agenda and any "
    "notes from last week, since the projector in that room is not working.",
    "Rivers carry sand and small stones from the mountains down to the coast. Over many years this material "
    "builds up near the mouth of the river and slowly forms a wide, flat delta.",
    "The garden is divided into four sections, each with its own type of soil. Tomatoes and beans grow along the "
    "southern fence, while herbs are planted in pots near the kitchen door.",
    "Before starting the machine, check that the water tank is full and the filter is in place. The green light "
    "on the front panel will turn on once the system is ready to use.",
    "The museum is organized by period, beginning with the oldest objects on the ground floor. Each room has a "
    "short description on the wall and a bench where visitors can sit and rest.",
    "Our office will be closed on Monday for routine maintenance of the heating system. Messages sent during "
    "that time will be answered on Tuesday morning in the order they were received.",
    "Bees visit many flowers in a single trip, collecting nectar and carrying pollen from one plant to the next. "
    "This helps fruit trees and many garden plants produce their seeds.",
    "The bus to the airport stops outside the hotel every half hour during the day. Tickets can be bought from "
    "the driver, and there is space for luggage at the back of the vehicle.",
    "A standard deck contains cards in four suits, and each suit runs from the ace to the king. Many simple "
    "games can be learned in a few minutes with nothing more than a single deck.",
    "Paint the wall with a thin first coat and wait until it is completely dry. A second coat usually gives an "
    "even color, and the brushes should be washed in warm water afterward.",
    "The town hall stands at the center of the square, across from the post office and a small bakery. On "
    "market days the square is filled with stalls selling fruit, bread and cheese.",
    "Clouds form when warm air rises and cools, causing water vapor to condense into tiny droplets. Depending on "
    "height and temperature, these droplets can grow into rain, snow or hail.",
    "The report is divided into three parts. The first describes the method, the second presents the "
    "measurements, and the third compares them with the results of earlier studies.",
    "To reset the password, open the settings page and choose the security tab. A link will be sent to the "
    "email address on file, and it remains valid for one hour.",
    "The bridge was built of local stone and has carried traffic across the valley for many years. A narrow "
    "footpath runs along one side, separated from the road by a low wall.",
    "Fresh bread keeps best in a paper bag at room temperature. If it will not be eaten within a couple of days, "
    "it can be sliced, wrapped tightly and stored in the freezer.",
    "The ferry crosses the bay several times each morning and returns in the evening. Passengers are asked to "
    "arrive a few minutes early so that the boat can leave on schedule.",
    "Each chapter of the manual ends with a short summary and a list of questions. Readers who prefer to skip "
    "ahead can use the index at the back to find a particular topic.",
    "The park has a paved path that loops around the pond and passes the playground and the tennis courts. "
    "Benches are placed along the path at regular intervals for anyone who wants to rest.",
    "Moss grows well on the north side of trees and rocks, where the surface stays cool and damp. It spreads "
    "slowly and can cover a large area over the course of several seasons.",
    "The new schedule takes effect at the start of next month. Morning classes will begin a little later, and "
    "the lunch break will be extended to make room for the additional sessions.",
)
#: The speech a base must take at the English character rate (s).
EXPECTED_S = (8.0, 15.0)

FAMILY_N = {"instruct": len(BASES) * (1 + len(CATEGORIES)),
            "instruct_v2": len(BASES) * (1 + len(CATEGORIES))}

#: Conversational, emotionally flexible passages for `instruct_v2`: neutral enough to be read
#: matter-of-factly on the uninstructed take, yet human enough that happy, sad, angry, whispered,
#: shouted, fast, slow, and pitch-shifted deliveries all sound natural (unlike dry encyclopedia prose).
BASES_V2 = (
    "I just got off the phone with the office, and they told me what they finally decided about our application. "
    "We will know for sure by tomorrow morning once the letter arrives.",
    "They called from the front desk a minute ago to say that the package finally showed up after being delayed all week. "
    "It is sitting downstairs waiting for someone to sign for it.",
    "We have been waiting out here for almost an hour and nobody has come by to tell us what is going on. "
    "I thought they said the doors were supposed to open right on time.",
    "My neighbor knocked on the door this morning with news about the old house at the end of the street. "
    "After all these years, everything over there is about to change.",
    "I ran into an old friend from college at the train station while I was waiting for the afternoon express. "
    "We only had a few minutes to talk before the announcement came over the speakers.",
    "The manager pulled everyone into the hallway right before lunch to explain the new plan for next month. "
    "Nobody expected things to move this quickly after such a quiet winter.",
    "We checked the schedule twice before leaving the house, yet somehow the last bus had already pulled away. "
    "Now we have to figure out how to get across town before dark.",
    "I opened the envelope on the kitchen table and read the note twice to make sure I understood every word. "
    "It was not at all what I had been expecting to hear this week.",
    "The doctor came back into the room with the test results and sat down across from us. "
    "Everything we had been wondering about for the past month was finally clear.",
    "Someone left a message on my voicemail last night asking if we still wanted to go through with the trip. "
    "After all the planning we put into it, I need to decide by tonight.",
    "We walked back to the harbor just as the sun was going down and saw the boat coming around the point. "
    "Everyone standing along the pier started pointing toward the water at the same time.",
    "I tried calling twice this afternoon to let you know that the reservation had been moved to another room. "
    "By the time anyone answered, the whole group was already on the way over.",
    "The coach gathered the team near the sideline after the final whistle and spoke to us for a long minute. "
    "None of us had ever seen the season end quite like that before.",
    "My sister sent a message from the airport saying her flight had been held at the gate for another hour. "
    "She is going to miss the dinner unless the crew gets them in the air soon.",
    "We found the box of old photographs in the back of the closet while cleaning out the spare room. "
    "Half of the pictures were from the summer we spent by the lake.",
    "The landlord slipped a notice under the door saying the building work will start bright and early on Monday. "
    "They expect the hallway to stay closed for at least three days.",
    "I checked the bank statement after dinner and noticed a charge from a store I have never visited. "
    "Now I have to spend tomorrow morning on the phone sorting the whole thing out.",
    "The teacher handed back the graded folders at the end of class and asked a few of us to stay behind. "
    "I had no idea what she was going to say until she opened my notebook page.",
    "We drove all the way out to the coast only to find the road closed a mile before the overlook. "
    "The sign said they would not reopen the gate until the storm passed.",
    "My brother walked through the front door without warning, carrying a suitcase and grinning from ear to ear. "
    "Nobody in the family even knew he was coming back this month.",
    "The committee met for three hours behind closed doors before stepping out to announce their choice. "
    "Everyone in the lobby went completely quiet the moment the chair began to speak.",
    "I left my keys on the counter at the shop and did not realize it until I was halfway home. "
    "Luckily the clerk was still locking up when I ran back to the corner.",
    "They finished painting the studio late last night and finally took down the paper covering the windows. "
    "Walking inside this morning felt like stepping into a completely different place.",
    "We watched the lights flicker twice during the storm before the whole block went completely dark. "
    "For a few seconds nobody moved, and then everyone started looking for a flashlight.",
)


def text_units(s):
    return sum(c.isalnum() for c in s)


def make_items(bases=BASES):
    """Per base (in order) its `neutral` item, then one item per category with the rotated phrasing."""
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    items = []
    for b, text in enumerate(bases):
        base_id = f"b{b + 1:02d}"
        units = text_units(text)
        common = {"text": text, "base_id": base_id, "expected_s": round(units / rate, 2), "text_units": units,
                  "source": "authored"}
        items.append({"uttid": f"uttid_{len(items) + 1}", **common, "category": "neutral", "measure": None,
                      "phrasing_style": None, "phrasing_id": None, "instruction": None})
        for c, cat in enumerate(CATEGORIES):
            k = (b + c) % len(PHRASING_STYLES)
            instruction = PHRASINGS[cat][k]
            items.append({"uttid": f"uttid_{len(items) + 1}", **common, "category": cat, "measure": MEASURES[cat],
                          "phrasing_style": PHRASING_STYLES[k], "phrasing_id": f"{cat}/{PHRASING_STYLES[k]}",
                          "instruction": instruction, "gen": {"instructions": instruction}})
    return items


def make_items_v2(bases=BASES_V2):
    """`instruct_v2`: 24 conversational bases split evenly into two conditioning arms:
      * first half (`c01..c12`, `voice_mode="cloned"`): cloned voice prompt + style instruction
      * second half (`v01..v12`, `voice_mode="voice_design"`): no reference voice (`gen.no_voice=True`),
        so pitch/emotion/style instructions don't fight a neutral cloned reference voice.
    """
    rate = LENGTHSWEEP_CHAR_RATE["en"]
    half = len(bases) // 2
    items = []
    for b, text in enumerate(bases):
        no_voice = b >= half
        voice_mode = "voice_design" if no_voice else "cloned"
        base_id = f"v{b - half + 1:02d}" if no_voice else f"c{b + 1:02d}"
        units = text_units(text)
        common = {"text": text, "base_id": base_id, "voice_mode": voice_mode,
                  "expected_s": round(units / rate, 2), "text_units": units, "source": "authored"}
        neu = {"uttid": f"uttid_{len(items) + 1}", **common, "category": "neutral", "measure": None,
               "phrasing_style": None, "phrasing_id": None, "instruction": None}
        if no_voice:
            neu["gen"] = {"no_voice": True}
        items.append(neu)
        for c, cat in enumerate(CATEGORIES):
            k = (b + c) % len(PHRASING_STYLES)
            instruction = PHRASINGS[cat][k]
            gen = {"instructions": instruction, **({"no_voice": True} if no_voice else {})}
            items.append({"uttid": f"uttid_{len(items) + 1}", **common, "category": cat, "measure": MEASURES[cat],
                          "phrasing_style": PHRASING_STYLES[k], "phrasing_id": f"{cat}/{PHRASING_STYLES[k]}",
                          "instruction": instruction, "gen": gen})
    return items


def items_instruct():
    """The family's 240 items."""
    return make_items()


def items_instruct_v2():
    """The v2 family's 240 items (120 cloned + 120 voice_design on conversational passages)."""
    return make_items_v2()
