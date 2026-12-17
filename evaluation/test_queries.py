"""
Test query set for benchmarking, mirroring the mix of query types the
paper evaluated (30 sessions / 119 queries spanning respiratory,
mental-health, musculoskeletal, dermatological, and ophthalmological
complaints -- see paper Sec. IV and Table 3).

Add more queries here to scale up the benchmark; keep the mix varied
across body systems and vague vs. specific phrasing, since the paper
specifically tests the system's behavior on vague/insufficient input.
"""

TEXT_QUERIES = [
    "I have been having cough and cold for 3 months and have observed a deterioration in my weight and don't feel like eating, accompanied with pain in chest",
    "I often feel like I'm not good enough, and I keep doubting myself even when others tell me I'm doing fine. I can't stop overthinking every little mistake.",
    "I am experiencing sharp pain in my lower back, especially when I sit for long periods. It has been affecting my daily activities. What could be causing this?",
    "what is happening to my face I have an itching sensation",
    "I have been having blurred vision",
    "I have had cold from 4 days, my nose keeps on getting blocked, and my ears also feel closed, I also feel slight headache sometimes, What is the problem?",
    "sudden severe headache with a stiff neck and sensitivity to light",
    "I've been extremely thirsty and urinating a lot more than usual for the past two weeks",
    "my knee has been swollen and warm to the touch after I twisted it playing football",
    "I get chest tightness and shortness of breath when I climb stairs, it started a week ago",
    "small itchy red bumps appeared on my arm after gardening yesterday",
    "I've had a persistent low mood and lost interest in things I used to enjoy for the past month",
]

# Image-based queries need a local image file path; leave empty by
# default since the demo doesn't ship medical images. Add tuples of
# (image_path, accompanying_question) to test the multimodal path.
IMAGE_QUERIES = [
    # ("path/to/rash.jpg", "I have been having an itching and pain sensation on my neck for a few days with these rashes now visible what could it be?"),
]
