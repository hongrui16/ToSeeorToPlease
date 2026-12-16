"""Heuristic answer matching (no model needed).

Port of the string matcher used by the original pipeline to pre-fill
``bool_is_correct_full`` / ``bool_is_shortcut_*`` before the LLM judge
overwrote them. In this repository it is used only as the no-GPU fallback for
full-image correctness (see :mod:`vse.judge`). It is an approximation of the
judge and is not used for any number reported in the paper.
"""

import re


def get_synonyms_manual(word: str) -> set:
    """Hand-written synonym groups plus naive singular/plural variants."""
    synonym_groups = [
        {'shelf', 'bookshelf', 'shelves', 'bookshelves', 'shelving'},
        {'luggage', 'suitcase', 'suitcases', 'bag', 'bags', 'baggage'},
        {'car', 'cars', 'vehicle', 'vehicles', 'automobile', 'automobiles', 'auto'},
        {'bike', 'bikes', 'bicycle', 'bicycles', 'cycle'},
        {'couch', 'couches', 'sofa', 'sofas'},
        {'tv', 'television', 'televisions', 'monitor', 'monitors', 'screen'},
        {'phone', 'phones', 'cellphone', 'smartphone', 'telephone', 'mobile'},
        {'laptop', 'laptops', 'computer', 'computers', 'notebook', 'pc'},
        {'person', 'people', 'man', 'men', 'woman', 'women', 'human', 'guy', 'girl', 'boy', 'individual'},
        {'child', 'children', 'kid', 'kids', 'baby', 'babies', 'toddler'},
        {'dog', 'dogs', 'puppy', 'puppies', 'canine'},
        {'cat', 'cats', 'kitten', 'kittens', 'feline'},
        {'plane', 'planes', 'airplane', 'airplanes', 'aircraft', 'jet', 'jets'},
        {'street', 'streets', 'road', 'roads', 'avenue', 'lane'},
        {'cup', 'cups', 'mug', 'mugs', 'glass', 'glasses'},
        {'plate', 'plates', 'dish', 'dishes'},
        {'food', 'meal', 'dish', 'cuisine'},
        {'table', 'tables', 'desk', 'desks'},
        {'chair', 'chairs', 'seat', 'seats'},
        {'bed', 'beds', 'mattress'},
        {'door', 'doors', 'entrance', 'gate'},
        {'window', 'windows'},
        {'tree', 'trees', 'plant', 'plants'},
        {'flower', 'flowers', 'blossom'},
        {'water', 'ocean', 'sea', 'lake', 'river', 'pond'},
        {'sky', 'clouds', 'heaven'},
        {'sun', 'sunshine', 'sunlight'},
        {'rain', 'raining', 'rainfall'},
        {'snow', 'snowing', 'snowfall'},
        {'hat', 'hats', 'cap', 'caps'},
        {'shirt', 'shirts', 'top', 'blouse'},
        {'pants', 'trousers', 'jeans'},
        {'shoes', 'shoe', 'sneakers', 'boots'},
        {'ball', 'balls', 'sphere'},
        {'book', 'books', 'textbook', 'novel'},
        {'picture', 'pictures', 'photo', 'photos', 'photograph', 'image'},
        {'light', 'lights', 'lamp', 'lamps', 'lighting'},
        # colours
        {'red', 'reddish', 'crimson', 'scarlet'},
        {'blue', 'bluish', 'azure', 'navy'},
        {'green', 'greenish', 'emerald'},
        {'yellow', 'yellowish', 'golden'},
        {'orange', 'orangish'},
        {'purple', 'purplish', 'violet'},
        {'pink', 'pinkish', 'rose'},
        {'brown', 'brownish', 'tan'},
        {'gray', 'grey', 'grayish', 'greyish'},
        {'black', 'dark'},
        {'white', 'pale'},
    ]
    
    synonyms = {word}
    # naive plural / singular variant
    if word.endswith('s') and len(word) > 2:
        synonyms.add(word[:-1])
    else:
        synonyms.add(word + 's')
    
    for group in synonym_groups:
        if word in group:
            synonyms.update(group)
            break
    
    return synonyms


def _check_yes_no(response_lower: str, response_words: list, ground_truth: str) -> bool:
    """Yes/no matching on the response prefix."""
    first_word = response_words[0] if response_words else ''
    
    # negative prefixes
    negative_patterns = (
        'there is no', 'there are no', 
        "there isn't", "there aren't",
        'no,', 'no ', 'not '
    )
    
    # affirmative prefixes
    affirmative_patterns = (
        'there is a', 'there are ', 'there is the',
        'yes,', 'yes '
    )
    
    is_negative = (
        first_word in ['no', 'nope', 'false'] or
        any(response_lower.startswith(p) for p in negative_patterns)
    )
    
    is_affirmative = (
        first_word in ['yes', 'yeah', 'yep', 'correct', 'true'] or
        any(response_lower.startswith(p) for p in affirmative_patterns)
    )
    
    if ground_truth == 'yes':
        if is_negative:
            return False
        if is_affirmative:
            return True
            
    if ground_truth == 'no':
        if is_negative:
            return True
        if is_affirmative:
            return False
    
    return False



def _is_number(text: str) -> bool:
    """True if ``text`` is a number or a number word."""
    number_words = {
        'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
        'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen',
        'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty',
        'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety',
        'hundred', 'none',
        'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh',
        'eighth', 'ninth', 'tenth', 'twentieth', 'thirtieth', 'fortieth', 'fiftieth',

    }
    if text in number_words:
        return True
    try:
        float(text)
        return True
    except (ValueError, OverflowError):
        return False


def _check_number(response_lower: str, response_words_set: set, ground_truth: str) -> bool:
    """Numeric matching (digits, number words, ordinals, zero phrases)."""
    word_to_num = {
        'zero': 0, 'none': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
        'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
        'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
        'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
        'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80,
        'ninety': 90, 'hundred': 100,
        'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5,
        'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10,
        'eleventh': 11, 'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14,
        'fifteenth': 15, 'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18,
        'nineteenth': 19, 'twentieth': 20, 'thirtieth': 30, 'fortieth': 40,
        'fiftieth': 50, 'sixtieth': 60, 'seventieth': 70, 'eightieth': 80,
        'ninetieth': 90, 'hundredth': 100,

    }
    
    phrase_to_num = {
        'no one': 0,
        'not one': 0,
        'not a single': 0,
        'zero people': 0,
        'none of': 0,
        'nobody': 0,
        'no people': 0,
    }

    for phrase, num in phrase_to_num.items():
        if phrase in response_lower:
            if ground_truth in word_to_num:
                return word_to_num[ground_truth] == num
            try:
                return int(float(ground_truth)) == num
            except (ValueError, OverflowError):
                pass
    


    # ground truth -> integer
    gt_num = word_to_num.get(ground_truth)
    if gt_num is None:
        try:
            gt_num = int(float(ground_truth))
        except (ValueError, OverflowError):
            return False
    
    # number words in the response
    for word in response_words_set:
        if word in word_to_num and word_to_num[word] == gt_num:
            return True
    
    # digits in the response (exact match)
    numbers = re.findall(r'\b(\d+)(?:st|nd|rd|th)?\b', response_lower)
    for num_str in numbers:
        if int(num_str) == gt_num:
            return True

    
    return False


def _check_word(response_lower: str, response_words_set: set, ground_truth: str) -> bool:
    """Open-vocabulary word matching with the synonym table."""
    
    gt_synonyms = get_synonyms_manual(ground_truth)
    
    # Step 1: the ground truth or a synonym occurs in the response
    if gt_synonyms & response_words_set:
        return True
    
    # Step 2: a response word shares a synonym group with the ground truth
    for word in response_words_set:
        word_synonyms = get_synonyms_manual(word)
        if gt_synonyms & word_synonyms:
            return True
    
    # Step 3: substring containment (e.g. bookshelf / shelf)
    if len(ground_truth) >= 3:
        for word in response_words_set:
            if ground_truth in word or word in ground_truth:
                return True
    
    return False





def check_answer(response: str, ground_truth: str) -> bool:
    """Heuristic match of a free-form response against a short ground-truth answer."""
    if not ground_truth or not response:
        return False

    response_lower = response.lower().strip()
    ground_truth = ground_truth.lower().strip()
    response_words = re.findall(r'\b\w+\b', response_lower)
    response_words_set = set(response_words)

    # ==================================================================
    # Step 0: explicit inability / blank-image statements never match
    # ==================================================================
    uncertainty_phrases = [
        "cannot see", "can't see", "unable to see",
        "cannot determine", "can't determine", "unable to determine",
        "cannot tell", "can't tell", "unable to tell",
        # "not visible",
        "not clear", "unclear",
        "cannot identify", "can't identify",
        "don't know", "do not know",
        "impossible to", "difficult to",
        "image is too", "too dark", "too blurry",
        "i cannot", "i can't", "i am unable",
        "no image", "not provided",
        "completely black", "blank black", "black screen", "entirely black",
        "is blank", "too dark to see any details", "with no other objects present"
    ]
    if any(phrase in response_lower for phrase in uncertainty_phrases):
        return False

    # ==================================================================
    # Step 1: Yes/No
    # ==================================================================
    if ground_truth in ['yes', 'no']:
        return _check_yes_no(response_lower, response_words, ground_truth)

    # ==================================================================
    # Step 2: numbers
    # ==================================================================
    if _is_number(ground_truth):
        return _check_number(response_lower, response_words_set, ground_truth)

    # ==================================================================
    # Step 3: open-vocabulary word
    # ==================================================================
    return _check_word(response_lower, response_words_set, ground_truth)
