import joblib
import json
import os
from feature_extractor import FeatureExtractor


def predict(texts, model_path="best_model.joblib", reference_models_path="reference_models_3.joblib"):
    """
    Predict whether texts are human or AI generated.
    
    Args:
        texts: str or list of str
        model_path: path to saved classifier pipeline
        reference_models_path: path to saved reference bytes
    
    Returns:
        List of dicts with prediction results
    """
    # Load model and reference models
    pipeline         = joblib.load(model_path)
    reference_models = joblib.load(reference_models_path)

    # Recreate extractor with reference models
    extractor = FeatureExtractor(reference_models=reference_models)

    if isinstance(texts, str):
        texts = [texts]

    results = []
    for i, text in enumerate(texts):
        print(f"  Processing text {i+1}/{len(texts)}...", flush=True)

        # Extract features
        features = extractor.extract(text)

        # Convert to DataFrame row (same format as training)
        import pandas as pd
        df_row = pd.DataFrame([features])

        # Predict
        pred = pipeline.predict(df_row)[0]
        if pred == 0:
            label = "deepseek"
        elif pred == 1:
            label = "human"
        elif pred == 2:
            label = "llama"
        else:
            label = "gpt-oss"

        # Confidence score if available
        confidence = None
        try:
            if hasattr(pipeline.named_steps["clf"], "predict_proba"):
                prob = pipeline.predict_proba(df_row)[0]
                confidence = f"{max(prob):.2%}"
            elif hasattr(pipeline.named_steps["clf"], "decision_function"):
                score = pipeline.decision_function(df_row)[0]
                import numpy as np
                confidence = f"{1 / (1 + np.exp(-abs(score))):.2%}"
        except Exception:
            pass

        results.append({
            "text_preview": text[:80] + "..." if len(text) > 80 else text,
            "prediction":   label,
            "confidence":   confidence,
        })

    return results


def print_results(results):
    print("\n══ PREDICTIONS ══════════════════════════════")
    for i, r in enumerate(results, 1):
        conf_str = f"  confidence: {r['confidence']}" if r['confidence'] else ""
        print(f"\n[{i}] {r['prediction']}{conf_str}")
        print(f"    \"{r['text_preview']}\"")
    print()


if __name__ == "__main__":

    # ── Sample texts to test ──────────────────────────────────────────────────
    sample_texts = [
        # Likely AI
        #Chat GPT
        "Creativity often emerges in unexpected moments, shaped by curiosity and persistence. When people explore new ideas without fear of failure, they open the door to innovation and growth. Small experiments, even those that seem insignificant, can lead to meaningful discoveries over time. Consistency plays a crucial role, as progress is rarely the result of a single effort but rather a series of intentional steps. Learning from mistakes strengthens understanding and builds resilience. In a world that changes rapidly, adaptability becomes essential. By staying open-minded and engaged, individuals can continue to evolve, finding new ways to solve problems and express themselves effectively.",
        "On the edge of a jagged coastline stood a lighthouse that no longer served ships. Its light had gone out decades ago, yet locals claimed they sometimes saw a faint glow during storms. The structure was worn by salt and wind, its door hanging loosely on rusted hinges. Inside, spiral stairs creaked with every step, leading to a lantern room filled with dust and broken glass. No one knew who maintained it, or if anyone did at all. Still, fishermen swore the light appeared when danger approached, guiding them safely back, as if the lighthouse remembered its purpose.",
        "Imagine a planet where the sun never sets. The sky remains bright, casting endless daylight across oceans and land. At first, this might seem ideal, but life adapts in unexpected ways. Creatures evolve to create their own cycles of rest, using biological clocks instead of environmental cues. Humans living there struggle with sleep, often relying on artificial darkness to maintain routines. Over generations, culture shifts to accommodate continuous activity, blurring the line between day and night. Without darkness, people begin to miss the stars, realizing that constant light can be just as limiting as constant darkness.",

        #Gemini
        "In our modern era of constant digital stimulation, we have mistakenly come to view boredom as an enemy to be defeated. However, true creativity often requires the very emptiness we try so hard to avoid. When we fill every gap in our day—waiting for the bus, standing in line, or sitting in a quiet room—with a smartphone screen, we rob our brains of the incubation period necessary for deep thought. Boredom is the soil in which imagination grows. When the mind is forced to wander without a map, it begins to make unexpected connections and develop original ideas.",
        "In the year 2085, nature didn't grow from the soil; it was programmed. The Neon Orchard was a sprawling grid of fiber-optic trees located in the basement of a repurposed skyscraper. Each leaf was a translucent shard of glass that pulsed with a soft, cyan glow, filtering the city's recycled air through a series of chemical scrubbers. Children who had never seen a real forest would run their fingers along the warm, humming trunks, marveling at the synthetic pollen that drifted through the vents like glowing snow.",
        "We often believe that more options lead to greater freedom, yet the Paradox of Choice suggests that an abundance of paths can actually lead to paralysis and dissatisfaction. When we are presented with thirty different brands of cereal or a thousand different movies to stream, the mental energy required to make the perfect choice becomes exhausting. We fear the opportunity cost—the nagging suspicion that the path not taken was secretly better than the one we chose. To find true contentment in a world of infinite variety, one must learn the art of satisficing: choosing an option that meets our core needs and intentionally closing the door on the rest. Freedom, it turns out, is found not in having everything, but in being certain about what is enough.",

        #DeepSeek


        #Mistral

        #LLama
        "Hey, I just got back from the most amazing trip to Japan. The food was incredible, and the scenery was breathtaking. I visited Tokyo's famous Tsukiji Market and tried all sorts of fresh sushi. From there, I headed to Kyoto, where I explored ancient temples and gardens. One of my favorite experiences was visiting a traditional tea house, where I learned about the art of Japanese tea-making. The people were so friendly and welcoming, and I felt like I really got to experience the culture. Can't wait to go back and explore more!",
        "I've always been fascinated by space and the mysteries it holds. As I watched the stars twinkling above, I couldn't help but feel a sense of awe at the vastness of the universe. From the galaxies that stretch across billions of light-years to the tiny planets orbiting distant suns, our solar system is just one tiny piece of an enormous puzzle. The latest discoveries in space exploration have been mind-blowing - NASA's Perseverance rover has found evidence of ancient lakes on Mars, and the Hubble Space Telescope has revealed stunning images of nebulae and black holes. But it's not just about the science; it's also about the human spirit that drives us to explore and push beyond what we thought was possible. The International Space Station is a testament to our ability to work together as a global community, even in the most challenging of environments.",
        "Machine learning has emerged as one of the most significant advancements in artificial intelligence, transforming the way we approach data analysis and decision-making. The term 'machine learning' refers to a subset of AI that enables machines to learn from data without being explicitly programmed. This allows for rapid improvement in performance, reduced computational costs, and increased accuracy. Recent breakthroughs in deep learning techniques have enabled state-of-the-art results in image recognition, natural language processing, and predictive modeling. Applications are diverse, ranging from self-driving cars to personalized product recommendations. Key challenges include data quality issues, algorithmic bias, and interpretability concerns. As machine learning continues to evolve, it is essential to prioritize transparency, accountability, and human-centered design to ensure that these technologies serve the greater good. Regular updates on the latest developments will be crucial in shaping this rapidly expanding field.",
        



        #Human
        "I have nothing to suggest which could effectively settle the solution of this problem. The idea that man should receive intimation of his connection with the surrounding world by a direct feeling which aims from the outset at serving this purpose sounds so strange and is so incongruous with the structure of our psychology that one is justified in attempting a psycho-analytic, that is, genetic explanation of such a feeling. Whereupon the following lines of thought present themselves. Normally there is nothing we are more certain of than the feeling of our self, our own ego. It seems to us an independent unitary thing, sharply outlined against everything else. That this is a deceptive appearance, and that on the contrary the ego extends inwards without any sharp delimitation, into an unconscious mental entity which we call the id and to which it forms a façade, was first discovered by psycho-analytic research, and the latter still has much to tell us about the relations of the ego to the id. But towards the outer world at any rate the ego seems to keep itself clearly and sharply outlined and delimited. There is only one state of mind in which it fails to do this—an unusual state, it is true, but not one that can be judged as pathological.",
        "The richest body of psychological and sociological facts is found in the files of the institutions for the care of the mentally disordered, although the material available in general hospitals is of value. The case history of a patient in a good mental hospital is a document to which many have contributed. There is a report of the physical condition of the patient as it is revealed in the routine examination on his admission to the institution. This may be supplemented by transcripts of previous and subsequent examinations. There is also to be found the rating attained by the subject on several general-intelligence and special-aptitude tests. There is a report of the preliminary interview and the diagnosis by the psychiatrist. This is amplified by a summary of the proceedings at staff conferences to which the patient is presented, and which is attended by the whole body of physicians and psychiatric social workers attached to the hospital. The usual routine is for the physician and social worker in charge to present a summary of the case, to introduce the patient for observation, and to engage in general colloquy upon the diagnosis and therapy after the patient has been escorted out of the room.",
        "Children are born idealists, and surely it ought to be the duty of all to make those ideals higher and of a strength that will last through life. The only ideal that the average child has nowadays is ‘how to get on,’ and in the getting on if the other fellow goes to the wall no matter; the ideal of Physical and Mental culture ought to be of the highest and the greatest purity, and it is only possible to instil this into the very young. All chance of pure thinking as regards the body is generally entirely shattered by nurses and parents before a child reaches four or five years of age: its body is made a shameful thing to hide as much as possible and never to be referred to. If you want to feel real shame, and understand the impure manner in which the body is regarded, watch small children in any well-to-do nursery being washed by their nurses; instead of being taught that their body is a beautiful and sacred thing and one of God’s greatest works, they are made to believe it is a shameful thing. Little harmless questions that all children ask and which ought to get straight, sensible answers, are greeted with giggles or winks, and the child is told not to ask naughty questions. Thus at the beginning of their lives is planted the little, creeping, insidious, dirty growth. All children will think about their bodies, it is right and natural that they should do so; only those thoughts must be guided into pure, sensible channels, not left in black ignorance, except for the unclean hints dropped by many who, to our shame be it said, have children in their charge.",
        "We descended a broad stairway with wide oak bannisters on either side, the lower steps flaring out to at least a dozen feet to the left of the center of a great audience hall. In front was a huge doorway, evidently the main entrance to the house. Small, diamond-shaped, leaded glass windows lined either side and the top of the massive two-leaved door; plain square cut-glass lighted lamps, presenting the appearance of vases, cast their glow to meet that of similar lamps on the staircase. Stretching away to the right was a table, its polished surface glistening as though alive, as far as my vision could penetrate in the subdued light thrown by a row of lamps set into the walls. Heavy black oak paneling went from polished floor to beamed ceiling, and apparently some fifteen to twenty feet away the dying embers of a wood fire in a mass of carving sent up little spurts of flame, throwing shadows back of beams that looked colossal. A medieval hall, lifted bodily from some old-world castle, an Elsinore, some Baron’s lair, where lolled and drank and quarreled, brutal but brave, a race of desperate men, happily long extinct.",
        "The theologian of a century or so ago undoubtedly found that Lipsius had contributed something to religious thought, but to us, in this century of freedom in such matters, Justus Lipsius is chiefly a subject for antiquarian curiosity, just as he was to Bayle. It would be idle to speculate on the present-day value of his _Diva Virgo Hallensis_, or his _Diva Sichemiensis_, written for the Jesuits, when late in his life he had accepted the professorship of Latin in the Colegium Buslidanium at Louvain and had become, to quote from Bayle, “a bigot, like a silly woman.” The polite literature which Lipsius taught at Louvain, in a manner “very glorious to him,” is quite unread to-day; it is unnecessary now when so much polite literature has been, and is constantly being, added to the world’s carefully shelved stock. Whatever defects of matter or style our writer may have had, like all the humanists he served a great purpose in retailing to further generations--and especially to librarians--the opinions of the classic writers on the history of libraries. It is not for us, who have received so great a favour at his hands, to criticise his scholarship, as some have done,--as does one writer who says, speaking of one of his mental tendencies, “The other, derived from his Jesuit training, showed itself in his merely rhetorical or verbal view of classical literature, of which the one interest lay in its style.” Neither need we concern ourselves with his tendency to change his religious point of view,--now Jesuit, now Lutheran, now Calvinist, now Romanist.",
        "The standard framework for understanding Iran’s information controls treats the regime’s tactics primarily as censorship: blocking, filtering, surveilling, flooding, and shutting down connectivity. Iran has spent two decades investing in building the infrastructure for information suppression, an effort that accelerated dramatically since the Woman, Life, Freedom uprising of 2022. But censorship, or the subtractive idea that the regime is taking something away, only partially explains what is happening in Iran. The more important question is: What is the regime constructing in place of an open internet, and why does it need to build it now? The regime’s survival strategy depends on coercion and fear. Authorities have met the uprisings of 2019, 2022, and 2026 with militarized crackdowns of escalating brutality. Spreading fear and manipulating information are not mutually exclusive: They are layers of the same system, each enabling the other. The surveillance identifies whom to target. The shutdown covers up the killing. The propaganda and disinformation fills the silence the shutdown creates. Conditional internet access grants connectivity only to those deemed loyal by the regime and capable of serving its interests.",
        "Russia is reported to be planning a full block of popular messaging app Telegram on April 1, 2026. This follows six months of creeping pressure, with the authorities stopping calls via the app, experimenting with a complete shutdown in some regions, and, in February, slowing its functionality nationwide. WhatsApp is currently being subjected to a similar process—and Viber, Signal, Discord, and Facebook Messenger have already been entirely blocked. Nevertheless, Telegram is a special case. With almost 96 million users, it’s Russia’s most popular messaging app. As well as a social network, it’s also a media outlet, a tool to disseminate propaganda, and a source of uncensored information. Almost all Russian state agencies have Telegram channels, including the Kremlin. As do opposition politicians, independent journalists, and uncensored media outlets. Telegram is also used by Russian soldiers to pass on battlefield coordinates, hold meetings, and talk to their families. In other words, Telegram is simultaneously a means of communication, a propaganda vehicle, and a source of problems for the Kremlin. The goal of purging the Russian internet of everything that cannot be controlled means it should be blocked. But such a block also creates a lot of inconvenience—for ordinary Russians, the armed forces, and businesses.",
        "In South Korea, where all able-bodied men must serve in the armed forces, “Have you done your military duty?” is a common put down for a man considered irresponsible or not patriotic enough. It was this enormous societal pressure that compelled all seven members of BTS to suspend their careers and join the military. When South Korea sets aside the historic center of Seoul for BTS to stage its comeback concert on Saturday, it is not only celebrating the group’s global popularity. It is also recognizing the young men who forsook millions of dollars in personal earnings to do their military duty, at a time when children of the country’s rich and powerful are often accused of dodging the draft. “I learned from my time in the military that while we were on the stage, there were people defending the country making it possible for us to do what we did,” the BTS member RM said in June after he was discharged. South and North Korea are still technically at war, after a truce halted the 1950-53 Korean War. South Korea considers its conscription system crucial to its defense against North Korea, and bills military duty as a sacred rite of passage for young men. But many have questioned the fairness of the system. Olympians or Asian Games medal-winners are excused on the grounds that they enhance national prestige. K-pop fans complain that their idols are denied the same privilege, even though K-pop has become a global phenomenon. Meanwhile, low-paid young men have to interrupt their studies or careers to serve for about 20 months.",
        "LeBron James started for the Los Angeles Lakers against the Miami Heat on Thursday night, making it the 1,611th regular-season game of his career and tying Robert Parish’s all-time NBA mark. Parish — dubbed “Chief” during much of his playing career — held the record for nearly 30 years. It belongs now to James, someone who has had the “King” moniker for much of his basketball life and now has yet another record on what seems like an endless resume of accomplishment within the game. “I think he understands the importance of his position,” Lakers coach JJ Redick said Thursday. “And he talks all the time about not cheating the game and recognizing that he is one of the all-time greats. With that comes a lot of responsibility, and he does everything he can to live up to that responsibility.” The games played mark is the latest entry on a long list of NBA records for James, who has the league’s all-time top spot in a number of categories including points scored, minutes played, field goals made and field goals attempted. He’s also the NBA record holder with 23 seasons played, 22 All-Star selections and 21 All-NBA team selections. “You just have to absolutely respect his level of competitive spirit,” Heat coach Erik Spoelstra said. “He’s competing against not only the entire league, but he’s also competing against Father Time — and he’s giving Father Time hell.”"
    ]

    os

    # ── Run predictions ───────────────────────────────────────────────────────
    print("Loading best model...")
    results = predict(
        sample_texts,
        model_path="models_multiclass/best_model.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results)
    print("\n")
    """ print("GNB")
    results = predict(
        sample_texts,
        model_path="models_multiclass/model_GNB.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results)
    print("\n")
    print("KNN")
    results = predict(
        sample_texts,
        model_path="models_multiclass/model_KNN.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results)
    print("\n")
    print("SVM")
    results = predict(
        sample_texts,
        model_path="models_multiclass/model_SVM.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results) """
    print("\n")
    print("MLP")
    results = predict(
        sample_texts,
        model_path="models_multiclass/model_MLP.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results)
    print("\n")
    print("XGB")
    results = predict(
        sample_texts,
        model_path="models_multiclass/model_XGB.joblib",
        reference_models_path="reference_models_multiclass.joblib"
    )
    print_results(results)

    # ── Optional: test from a JSONL file ─────────────────────────────────────
    # Uncomment to test on texts from a file
    #
    # TEST_FILE = "test_samples.jsonl"
    # if os.path.exists(TEST_FILE):
    #     texts_from_file = []
    #     with open(TEST_FILE, "r", encoding="utf-8") as f:
    #         for line in f:
    #             obj = json.loads(line.strip())
    #             texts_from_file.append(obj["text"])
    #     results = predict(texts_from_file)
    #     print_results(results)