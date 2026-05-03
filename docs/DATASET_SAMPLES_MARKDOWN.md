# Contrastive NOT_ENTAILED Training Dataset - Sample Records

## Overview
- **Total Records**: 967
- **Format**: JSONL (with contrastive [Candidate NOT_ENTAILED] context)
- **File**: `output/train_contrastive_clean_967.jsonl`

---

## Record 1

### INPUT (What model receives)
```
“Why, sometimes I've believed as many as six impossible things before breakfast.”

[Candidate NOT_ENTAILED (for negative inference)]
Subject | is (inferred, confidence=0.5) | Impossible things cannot be true
Subject | is (inferred, confidence=0.5) | Believing impossible things is irrational
Subject | is (inferred, confidence=0.5) | The speaker is Alice (from Alice in Wonderland)
Subject | is (inferred, confidence=0.5) | Breakfast is a meal eaten in the morning
Subject | is (inferred, confidence=0.5) | The speaker is speaking to the White Rabbit
Subject | is (inferred, confidence=0.5) | The quote is from a book by Lewis Carroll
Subject | is (inferred, confidence=0.5) | The speaker is lying or joking

```

### OUTPUT (What model generates)
```
[ENTAILED]
Subject | is (observed, confidence=1.0) | The speaker is a character in a narrative context
Subject | is (observed, confidence=1.0) | The speaker has experienced belief in multiple propositions
Subject | is (observed, confidence=1.0) | The timeframe for these beliefs was before breakfast
Conclusion | is (inferred, confidence=0.5) | The speaker possesses a cognitive capacity for holding contradictory or impossible beliefs
Subject | is (observed, confidence=1.0) | The propositions believed were considered impossible
Subject | is (observed, confidence=1.0) | The quantity of impossible beliefs reached six
Conclusion | is (inferred, confidence=0.5) | The speaker's reality or logic differs from standard objective reality

[NON-ENTAILED]
Subject | is (inferred, confidence=0.5) | Impossible things cannot be true
Subject | is (inferred, confidence=0.5) | Believing impossible things is irrational
Subject | is (inferred, confidence=0.5) | The speaker is Alice (from Alice in Wonderland)
Subject | is (inferred, confidence=0.5) | Breakfast is a meal eaten in the morning
Subject | is (inferred, confidence=0.5) | The speaker is speaking to the White Rabbit
Subject | is (inferred, confidence=0.5) | The quote is from a book by Lewis Carroll
Subject | is (inferred, confidence=0.5) | The speaker is lying or joking

[CONCLUSION]

```

---

## Record 2

### INPUT (What model receives)
```
“If cats looked like frogs we'd realize what nasty, cruel little bastards they are. Style. That's what people remember.”

[Candidate NOT_ENTAILED (for negative inference)]
appearance | is (inferred, confidence=0.5) | determines realization of character
frogs | is (observed, confidence=1.0) | would look like cats (counterfactual condition)
cats | is (inferred, confidence=0.5) | would be realized as nasty if they looked like frogs
style | is (inferred, confidence=0.5) | is more memorable than character traits

```

### OUTPUT (What model generates)
```
[ENTAILED]
cats | is (observed, confidence=1.0) | nasty, cruel little bastards
cats | is (observed, confidence=1.0) | look like cats (implied by contrast with frogs)
people | is (observed, confidence=1.0) | remember style

[NON-ENTAILED]
appearance | is (inferred, confidence=0.5) | determines realization of character
frogs | is (observed, confidence=1.0) | would look like cats (counterfactual condition)
cats | is (inferred, confidence=0.5) | would be realized as nasty if they looked like frogs
style | is (inferred, confidence=0.5) | is more memorable than character traits

[CONCLUSION]

```

---

## Record 3

### INPUT (What model receives)
```
“All great and precious things are lonely.”

[Candidate NOT_ENTAILED (for negative inference)]
lonely people | is (inferred, confidence=0.5) | possess great and precious qualities
common things | is (inferred, confidence=0.5) | are not lonely
great and precious things | is (inferred, confidence=0.5) | are not common

```

### OUTPUT (What model generates)
```
[ENTAILED]
lonely things | is (observed, confidence=1.0) | are great and precious things
great and precious things | is (observed, confidence=1.0) | are lonely

[NON-ENTAILED]
lonely people | is (inferred, confidence=0.5) | possess great and precious qualities
common things | is (inferred, confidence=0.5) | are not lonely
great and precious things | is (inferred, confidence=0.5) | are not common

[CONCLUSION]

```

---

## Record 4

### INPUT (What model receives)
```
“Friendship- my definition- is built on two things. Respect and trust. Both elements have to be there. And it has to be mutual. You can have respect for someone, but if you don't have trust, the friendship will crumble.”

[Candidate NOT_ENTAILED (for negative inference)]
Friendship | has (observed, confidence=1.0) | two elements
You can have respect for someone | without (observed, confidence=1.0) | Trust

```

### OUTPUT (What model generates)
```
[ENTAILED]
Lack of Trust | leads to (observed, confidence=1.0) | Friendship crumbling
Friendship | is built on (observed, confidence=1.0) | Trust
Friendship | is built on (observed, confidence=1.0) | Respect
Friendship | requires (observed, confidence=1.0) | Mutual Trust
Friendship | requires (observed, confidence=1.0) | Mutual Respect
Respect | is (observed, confidence=1.0) | Mutual
Trust | is (observed, confidence=1.0) | Mutual

[NON-ENTAILED]
Friendship | has (observed, confidence=1.0) | two elements
You can have respect for someone | without (observed, confidence=1.0) | Trust

[CONCLUSION]

```

---

## Record 5

### INPUT (What model receives)
```
“The trouble is if you donâ€™t spend your life yourself, other people spend it for you.”

[Candidate NOT_ENTAILED (for negative inference)]
time | is (observed, confidence=1.0) | is equivalent to life
money | is (observed, confidence=1.0) | is a metaphor for life
society | is (observed, confidence=1.0) | always tries to control individuals

```

### OUTPUT (What model generates)
```
[ENTAILED]
vacuum of agency | is (inferred, confidence=0.5) | allows other people to spend it for you
spending life | is (inferred, confidence=0.5) | determines who controls the life
individual | is (observed, confidence=1.0) | has the capacity to spend their own life
other people spending it for you | is (inferred, confidence=0.5) | results in loss of personal control
not spending your own life | is (inferred, confidence=0.5) | creates a vacuum of agency
trouble | is (inferred, confidence=0.5) | is the loss of personal control over one's life
other people | is (observed, confidence=1.0) | have the capacity to spend life
life | is (observed, confidence=1.0) | exists as a resource to be spent

[NON-ENTAILED]
time | is (observed, confidence=1.0) | is equivalent to life
money | is (observed, confidence=1.0) | is a metaphor for life
society | is (observed, confidence=1.0) | always tries to control individuals

[CONCLUSION]

```

---

