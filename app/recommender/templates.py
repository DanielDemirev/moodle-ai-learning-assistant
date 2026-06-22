"""Template fallback recommendations per archetype (BG/EN).

Used when Ollama is not reachable, so the system always produces a
grounded, archetype-conditioned recommendation (review §3.2: recommend
on the engagement archetype, not the predicted grade).
"""

TEMPLATES = {
    "bg": {
        "consistent": (
            "Поддържаш редовен седмичен ритъм на работа в курса — това е "
            "най-силният предиктор за успешно завършване. Продължавай по същия "
            "начин и помисли за по-активно участие във форума и уикито, за да "
            "затвърдиш наученото."
        ),
        "declining": (
            "Активността ти в курса намалява през последните седмици спрямо "
            "началото. Опитай да си върнеш ритъма: задели 2–3 кратки сесии "
            "седмично за материалите и провери дали нямаш пропуснати задания."
        ),
        "crammer": (
            "Моделът ти на работа показва дълги периоди без активност, "
            "последвани от интензивни сесии преди крайни срокове. Разпредели "
            "работата на по-малки части през седмицата — редовният достъп до "
            "материалите води до по-добри резултати от ученето 'на калпак'."
        ),
        "disengaged": (
            "През последните седмици почти няма активност в курса. Започни с "
            "малка стъпка: влез в курса, прегледай текущите материали и "
            "задания и провери предстоящите срокове. При затруднения се свържи "
            "с преподавателя."
        ),
    },
    "en": {
        "consistent": (
            "You maintain a regular weekly rhythm in the course — the strongest "
            "predictor of successful completion. Keep it up, and consider more "
            "active forum and wiki participation to consolidate learning."
        ),
        "declining": (
            "Your course activity has been decreasing in recent weeks compared "
            "to the start. Try to restore your rhythm: schedule 2–3 short "
            "sessions per week and check for missed assignments."
        ),
        "crammer": (
            "Your pattern shows long inactive periods followed by intense "
            "bursts before deadlines. Spread the work into smaller parts across "
            "the week — regular engagement outperforms last-minute cramming."
        ),
        "disengaged": (
            "There has been almost no course activity in recent weeks. Start "
            "small: log in, review current materials and assignments, and check "
            "upcoming deadlines. Contact the instructor if you are stuck."
        ),
    },
}


def template_recommendation(archetype: str, lang: str = "bg") -> str:
    return TEMPLATES.get(lang, TEMPLATES["en"]).get(
        archetype, TEMPLATES[lang]["consistent"]
    )
