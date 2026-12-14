"""recommend.py - rule-based exercise tips for all 5 yoga poses.
These are general yoga suggestions, not medical advice."""

EXERCISES = {
    # Tree Pose
    "Straighten your standing leg": [
        "Mountain Pose (Tadasana) - 30 sec, to feel both legs straight",
        "Wall-supported Tree Pose - rest one hand on a wall",
    ],
    "Keep your body upright - do not lean": [
        "Mountain Pose with your back against a wall - 30 sec",
        "Plank hold - 20 sec, to strengthen the core",
    ],
    "Level your hips": [
        "Practise in front of a mirror and keep both hip bones even",
        "Warrior II (Virabhadrasana II) - 20 sec per side",
    ],
    "Raise your foot higher (inner calf or thigh)": [
        "Half Tree Pose - foot on the inner calf first, then slowly higher",
        "Butterfly stretch - 30 sec, to loosen the hips",
    ],
    "Move your foot off the knee joint": [
        "Half Tree Pose - foot on the inner calf, never on the knee",
    ],

    # Warrior II
    "Bend your front knee closer to 90 degrees": [
        "Low Lunge (Anjaneyasana) - 20 sec per side to open hip flexors",
        "Chair Pose (Utkatasana) - 20 sec to build quad endurance",
    ],
    "Keep your back leg straight": [
        "Pyramid Pose (Parsvottanasana) - 20 sec to lengthen hamstrings",
    ],
    "Raise both arms to shoulder height": [
        "Shoulder rolls and T-raises - 10 slow reps",
    ],
    "Keep your torso upright between your hips": [
        "Side Angle reach check - reach through both fingertips evenly",
    ],

    # Goddess Pose
    "Bend both knees deeper into a squat": [
        "Bodyweight sumo squats - 10 slow reps",
        "Butterfly stretch - 30 sec to improve inner-thigh mobility",
    ],
    "Keep your chest lifted and torso upright": [
        "Wall sit with back flat against a wall - 25 sec",
    ],
    "Bend elbows to cactus arms (around 90 degrees)": [
        "Wall angels - 8 slow reps to open chest and shoulders",
    ],

    # Plank Pose
    "Keep hips in line - do not sag or pike": [
        "Dead bug exercise - 8 reps per side for deep core control",
        "Forearm plank - 20 sec focusing on glute and core engagement",
    ],
    "Straighten both knees completely": [
        "Quad sets - tighten thighs and press knees straight for 15 sec",
    ],
    "Keep arms straight (or rest cleanly on forearms)": [
        "Tabletop shoulder taps - 6 slow taps per side",
    ],

    # Downward Dog
    "Lengthen legs - gently straighten your knees": [
        "Standing forward fold with bent-to-straight knee pedals - 20 sec",
    ],
    "Press through hands and straighten your arms": [
        "Tabletop wrist and shoulder press - hold 15 sec",
    ],
    "Lift hips high into an inverted V shape": [
        "Puppy Pose (Uttana Shishosana) - 25 sec to open shoulders",
    ],
}

PRAISE = ["Great form! Hold steady and breathe smoothly for 20-30 seconds."]


def recommend(messages):
    """messages: list of feedback strings. Returns a list of exercise tips."""
    tips = []
    for m in messages:
        for key, items in EXERCISES.items():
            if m.strip().lower() == key.lower():
                tips.extend(items)
    return tips or PRAISE
