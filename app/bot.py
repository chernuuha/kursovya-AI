import random
import pickle
import os
import logging
import traceback
from enum import Enum
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment
from dotenv import load_dotenv
from data.config import CONFIG
from sklearn.metrics.pairwise import cosine_similarity
from utils import clear_phrase, is_meaningful_text, extract_target, extract_product_name, extract_product_category, extract_price, Stats, logger, lemmatize_phrase, analyze_sentiment
from rapidfuzz import process, fuzz

# Загрузка токена
load_dotenv()
TOKEN = os.getenv('TELEGRAM_TOKEN')

# Состояния бота
class BotState(Enum):
    NONE = "NONE"
    WAITING_FOR_PRODUCT = "WAITING_FOR_PRODUCT"
    WAITING_FOR_TARGET = "WAITING_FOR_TARGET"
    WAITING_FOR_INTENT = "WAITING_FOR_INTENT"

# Намерения
class Intent(Enum):
    HELLO = "hello"
    BYE = "bye"
    YES = "yes"
    NO = "no"
    PRODUCT_TYPES = "product_types"
    PRODUCT_PRICE = "product_price"
    PRODUCT_AVAILABILITY = "product_availability"
    PRODUCT_RECOMMENDATION = "product_recommendation"
    FILTER_PRODUCTS = "filter_products"
    PRODUCT_INFO = "product_info"
    ORDER_PRODUCT = "order_product"
    COMPARE_PRODUCTS = "compare_products"

# Типы ответов
class ResponseType(Enum):
    INTENT = "intent"
    GENERATE = "generate"
    FAILURE = "failure"

# Класс бота
class Bot:
    def __init__(self):
        """Инициализация моделей."""
        try:
            with open('models/intent_model.pkl', 'rb') as f:
                self.clf = pickle.load(f)
            with open('models/intent_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open('models/dialogues_vectorizer.pkl', 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            with open('models/dialogues_matrix.pkl', 'rb') as f:
                self.tfidf_matrix = pickle.load(f)
            with open('models/dialogues_answers.pkl', 'rb') as f:
                self.answers = pickle.load(f)
        except FileNotFoundError as e:
            logger.error(f"Не найдены файлы модели: {e}\n{traceback.format_exc()}")
            raise

    def _update_context(self, context, replica, answer, intent=None):
        """Обновляет контекст пользователя."""
        context.user_data.setdefault('state', BotState.NONE.value)
        context.user_data.setdefault('current_product', None)
        context.user_data.setdefault('last_bot_response', None)
        context.user_data.setdefault('last_intent', None)
        context.user_data.setdefault('history', [])

        context.user_data['history'].append(replica)
        context.user_data['history'] = context.user_data['history'][-CONFIG['history_limit']:]
        context.user_data['last_bot_response'] = answer
        if intent:
            context.user_data['last_intent'] = intent

    def classify_intent(self, replica):
        """Классифицирует намерение пользователя."""
        replica_lemmatized = lemmatize_phrase(replica)
        if not replica_lemmatized:
            return None
        vectorized = self.vectorizer.transform([replica_lemmatized])
        intent = self.clf.predict(vectorized)[0]
        best_score = 0
        best_intent = None
        for intent_key, data in CONFIG['intents'].items():
            examples = [lemmatize_phrase(ex) for ex in data.get('examples', []) if lemmatize_phrase(ex)]
            if not examples:
                continue
            match = process.extractOne(replica_lemmatized, examples, scorer=fuzz.ratio)
            if match and match[1] / 100 > best_score and match[1] / 100 >= CONFIG['thresholds']['intent_score']:
                best_score = match[1] / 100
                best_intent = intent_key
        logger.info(
            f"Classify intent: replica='{replica_lemmatized}', predicted='{intent}', best_intent='{best_intent}', score={best_score}")
        return best_intent or intent if best_score >= CONFIG['thresholds']['intent_score'] else None

    async def _get_product_response(self, intent, product_name, replica, context):
        """Обрабатывает запросы, связанные с конкретным светильником."""
        if product_name not in CONFIG['products']:
            return "Извините, такого светильника нет в каталоге."
        responses = CONFIG['intents'][intent]['responses']
        answer = random.choice(responses)
        product_data = CONFIG['products'][product_name]
        answer = answer.replace('[product_name]', product_name)
        answer = answer.replace('[price]', str(product_data['price']))
        answer = answer.replace('[target]', product_data['target'])
        answer = answer.replace('[description]', product_data.get('description', 'отличный светильник'))

        # Реакция на тональность
        sentiment = analyze_sentiment(replica)
        if sentiment == 'positive':
            answer += " Рад, что вы в хорошем настроении! 😊"
        elif sentiment == 'negative':
            answer += " Кажется, вы не в духе. Новый светильник может помочь! 😊"

        # Отправка изображения для product_info
        if intent == Intent.PRODUCT_INFO.value:
            image = product_data.get('image')
            if image:
                try:
                    if image.startswith('http'):
                        await context.bot.send_photo(
                            chat_id=context._chat_id,
                            photo=image,
                            caption=answer
                        )
                        return None  # Текст отправлен как подпись
                    elif os.path.exists(image):
                        with open(image, 'rb') as photo:
                            await context.bot.send_photo(
                                chat_id=context._chat_id,
                                photo=photo,
                                caption=answer
                            )
                        return None  # Текст отправлен как подпись
                    else:
                        answer += " Извините, изображение светильника недоступно."
                except Exception as e:
                    logger.error(f"Ошибка отправки изображения: {e}")
                    answer += " Не удалось отправить изображение светильника."
            else:
                answer += " Изображение для этого светильника не задано."

        return f"{answer} Что ещё интересует?"

    def _find_product_by_context(self, replica, context):
        """Ищет светильник на основе контекста или категории."""
        last_response = context.user_data.get('last_bot_response', '')
        last_intent = context.user_data.get('last_intent', '')
        product_category = extract_product_category(replica)

        if last_response and 'Кстати, у нас есть' in last_response:
            return extract_product_name(last_response)
        elif product_category:
            suitable_products = [product for product, data in CONFIG['products'].items() if product_category in data.get('categories', [])]
            return random.choice(suitable_products) if suitable_products else None
        elif last_intent == Intent.PRODUCT_TYPES.value:
            for hist in context.user_data.get('history', [])[::-1]:
                hist_product = extract_product_name(hist)
                if hist_product:
                    return hist_product
                hist_category = extract_product_category(hist)
                if hist_category:
                    suitable_products = [product for product, data in CONFIG['products'].items() if hist_category in data.get('categories', [])]
                    if suitable_products:
                        return random.choice(suitable_products)
        return None

    def _handle_filter_products(self, target, price, product_category, context):
        """Обрабатывает фильтрацию светильников по целевой аудитории, цене и категории."""
        suitable_products = [
            product for product, data in CONFIG['products'].items()
            if (not target or target.lower() in data['target'].lower() or f'для {data["target"].lower()}' in target.lower())
            and (not price or data['price'] <= price)
            and (not product_category or product_category in data.get('categories', []))
        ]
        recent_products = [extract_product_name(h) for h in context.user_data.get('history', [])]
        suitable_products = [p for p in suitable_products if p not in recent_products]

        if not suitable_products:
            conditions = []
            if target:
                conditions.append(f"для {target}")
            if price:
                conditions.append(f"до {price} рублей")
            if product_category:
                conditions.append(f"в категории {product_category}")
            return f"Извините, нет светильников для {', '.join(conditions)}."

        products_list = ', '.join(suitable_products)
        if target and not price and not product_category:
            product_name = random.choice(suitable_products) if suitable_products else None
            if product_name:
                context.user_data['current_product'] = product_name
                context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
                return f"Для {target} советую {product_name}! Хотите узнать цену или описание?"
        return f"Вот что нашлось: {products_list}."

    async def get_answer_by_intent(self, intent, replica, context):
        """Генерирует ответ на основе намерения."""
        product_name = context.user_data.get('current_product')
        last_intent = context.user_data.get('last_intent', '')
        product_category = extract_product_category(replica)
        target = extract_target(replica)
        price = extract_price(replica)

        if intent not in CONFIG['intents']:
            return None
        responses = CONFIG['intents'][intent]['responses']
        if not responses:
            return None
        answer = random.choice(responses)

        sentiment = analyze_sentiment(replica)
        sentiment_suffix = ""
        if sentiment == 'positive':
            sentiment_suffix = " Рад, что вы в хорошем настроении! 😊"
        elif sentiment == 'negative':
            sentiment_suffix = " Кажется, вы не в духе. Давайте подберем светильник! 😊"

        if intent in [Intent.PRODUCT_PRICE.value, Intent.PRODUCT_AVAILABILITY.value, Intent.PRODUCT_INFO.value,
                      Intent.ORDER_PRODUCT.value]:
            if not product_name:
                product_name = self._find_product_by_context(replica, context)
                if product_name:
                    context.user_data['current_product'] = product_name
                    context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
                    return f"Из {product_category or 'светильников'} есть {product_name}. Хотите узнать цену, описание или заказать?{sentiment_suffix}"
                context.user_data['state'] = BotState.WAITING_FOR_PRODUCT.value
                return f"Какой светильник или категорию вы имеете в виду?{sentiment_suffix}"
            response = await self._get_product_response(intent, product_name, replica, context)
            return response

        elif intent == Intent.PRODUCT_RECOMMENDATION.value:
            if target:
                answer = self._handle_filter_products(target, None, product_category, context)
            else:
                context.user_data['state'] = BotState.WAITING_FOR_TARGET.value
                return f"Для чего нужен светильник? Например, для гостиной, кухни или офиса.{sentiment_suffix}"

        elif intent == Intent.FILTER_PRODUCTS.value:
            if target or price or product_category:
                answer = self._handle_filter_products(target, price, product_category, context)
            else:
                return f"Укажите для чего, цену или категорию для фильтрации.{sentiment_suffix}"

        elif intent == Intent.PRODUCT_TYPES.value:
            categories = random.sample([cat for product in CONFIG['products'].values() for cat in product.get('categories', [])],
                                       min(3, len(CONFIG['products'])))
            products = random.sample(list(CONFIG['products'].keys()), min(2, len(CONFIG['products'])))
            answer = f"У нас есть {', '.join(set(categories))} и светильники вроде {', '.join(products)}. Что интересно?{sentiment_suffix}"
            context.user_data['current_product'] = None

        elif intent == Intent.COMPARE_PRODUCTS.value:
            product1 = random.choice(list(CONFIG['products'].keys()))
            product2 = random.choice([p for p in CONFIG['products'].keys() if p != product1])
            answer = answer.replace('[product1]', product1).replace('[product2]', product2)
            context.user_data['current_product'] = product1
            answer += f" Что интересует: {product1} или {product2}?{sentiment_suffix}"

        elif intent == Intent.YES.value:
            if last_intent == Intent.HELLO.value:
                categories = random.sample(
                    [cat for product in CONFIG['products'].values() for cat in product.get('categories', [])],
                    min(3, len(CONFIG['products'])))
                answer = f"Отлично! У нас есть {', '.join(set(categories))}. Что хотите узнать?{sentiment_suffix}"
            elif last_intent in [Intent.PRODUCT_PRICE.value, Intent.PRODUCT_INFO.value, Intent.PRODUCT_AVAILABILITY.value,
                                 Intent.ORDER_PRODUCT.value]:
                if product_name:
                    answer = f"Цена на {product_name} — {CONFIG['products'][product_name]['price']} рублей. Что ещё интересует?{sentiment_suffix}"
                else:
                    answer = f"Назови светильник, чтобы я рассказал подробнее!{sentiment_suffix}"
            elif last_intent == Intent.PRODUCT_TYPES.value:
                products = random.sample(list(CONFIG['products'].keys()), min(2, len(CONFIG['products'])))
                answer = f"У нас есть {', '.join(products)}. Назови один, чтобы узнать больше!{sentiment_suffix}"
            elif last_intent == 'offtopic':
                answer = f"Хорошо, давай продолжим! Хочешь узнать про светильники?{sentiment_suffix}"
            else:
                answer = f"Хорошо, что интересует? Светильники для дома, офиса или заказ?{sentiment_suffix}"

        elif intent == Intent.NO.value:
            context.user_data['current_product'] = None
            context.user_data['state'] = BotState.NONE.value
            answer = f"Хорошо, какой светильник обсудим теперь?{sentiment_suffix}"

        if intent in [Intent.HELLO.value, Intent.PRODUCT_TYPES.value] and random.random() < 0.2:
            ad_product = random.choice([p for p in CONFIG['products'].keys() if p != product_name])
            answer += f" Кстати, у нас есть {ad_product} — отличный выбор для {CONFIG['products'][ad_product]['target']}!{sentiment_suffix}"

        context.user_data['last_intent'] = intent
        return answer

    def generate_answer(self, replica, context):
        """Генерирует ответ на основе диалогов."""
        replica_lemmatized = lemmatize_phrase(replica)
        if not replica_lemmatized or not self.answers:
            return None
        if not is_meaningful_text(replica):
            return None
        replica_vector = self.tfidf_vectorizer.transform([replica_lemmatized])
        similarities = cosine_similarity(replica_vector, self.tfidf_matrix).flatten()
        best_idx = similarities.argmax()
        if similarities[best_idx] > CONFIG['thresholds']['dialogues_similarity']:
            answer = self.answers[best_idx]
            logger.info(
                f"Found in dialogues.txt: replica='{replica_lemmatized}', answer='{answer}', similarity={similarities[best_idx]}")
            sentiment = analyze_sentiment(replica)
            if sentiment == 'positive':
                answer += " Рад, что ты в хорошем настроении! 😊"
            elif sentiment == 'negative':
                answer += " Кажется, ты не в духе. Новый светильник поможет! 😊"
            if random.random() < 0.3:
                ad_product = random.choice(list(CONFIG['products'].keys()))
                answer += f" Кстати, у нас есть {ad_product} — отличный выбор для {CONFIG['products'][ad_product]['target']}!"
            context.user_data['last_intent'] = 'offtopic'
            return answer
        logger.info(f"No match in dialogues.txt for replica='{replica_lemmatized}'")
        return None

    def get_failure_phrase(self, replica):
        """Возвращает фразу при неудачном запросе с учетом тональности."""
        product_name = random.choice(list(CONFIG['products'].keys()))
        answer = random.choice(CONFIG['failure_phrases']).replace('[product_name]', product_name)
        sentiment = analyze_sentiment(replica)
        if sentiment == 'positive':
            answer += " Ты в отличном настроении, давай найдем светильник! 😊"
        elif sentiment == 'negative':
            answer += " Не переживай, подберем что-то яркое! 😊"
        return answer

    async def _process_none_state(self, replica, context):
        """Обрабатывает состояние NONE."""
        product_name = extract_product_name(replica)
        if product_name:
            context.user_data['current_product'] = product_name
            context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
            sentiment = analyze_sentiment(replica)
            suffix = " Рад, что ты в хорошем настроении! 😊" if sentiment == 'positive' else " Кажется, ты не в духе. Давай найдем светильник? 😊" if sentiment == 'negative' else ""
            return f"Вы имеете в виду {product_name}? Хотите узнать цену, описание или заказать?{suffix}"

        product_category = extract_product_category(replica)
        if product_category:
            suitable_products = [product for product, data in CONFIG['products'].items() if product_category in data.get('categories', [])]
            if suitable_products:
                product_name = random.choice(suitable_products)
                context.user_data['current_product'] = product_name
                context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
                sentiment = analyze_sentiment(replica)
                suffix = " Ты в отличном настроении, давай продолжим! 😊" if sentiment == 'positive' else " Не грусти, найдем светильник! 😊" if sentiment == 'negative' else ""
                return f"Из {product_category} есть {product_name}. Хотите узнать цену, описание или заказать?{suffix}"
            sentiment = analyze_sentiment(replica)
            suffix = " В хорошем настроении? Давай попробуем другую категорию! 😊" if sentiment == 'positive' else " Не переживай, попробуем другую категорию! 😊" if sentiment == 'negative' else ""
            return f"У нас нет светильников в категории {product_category}. Попробуйте другую категорию!{suffix}"

        intent = self.classify_intent(replica)
        if intent:
            return await self.get_answer_by_intent(intent, replica, context)

        return self.generate_answer(replica, context) or self.get_failure_phrase(replica)

    async def _process_waiting_for_product(self, replica, context):
        """Обрабатывает состояние WAITING_FOR_PRODUCT."""
        product_name = extract_product_name(replica)
        if product_name:
            context.user_data['current_product'] = product_name
            context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
            sentiment = analyze_sentiment(replica)
            suffix = " Отличное настроение, да? 😊" if sentiment == 'positive' else " Давай найдем светильник! 😊" if sentiment == 'negative' else ""
            return f"Вы имеете в виду {product_name}? Хотите узнать цену, описание или заказать?{suffix}"
        product_category = extract_product_category(replica)
        if product_category:
            suitable_products = [product for product, data in CONFIG['products'].items() if product_category in data.get('categories', [])]
            if suitable_products:
                product_name = random.choice(suitable_products)
                context.user_data['current_product'] = product_name
                context.user_data['state'] = BotState.WAITING_FOR_INTENT.value
                sentiment = analyze_sentiment(replica)
                suffix = " В хорошем расположении духа? 😊" if sentiment == 'positive' else " Не грусти, найдем светильник! 😊" if sentiment == 'negative' else ""
                return f"Из {product_category} есть {product_name}. Хотите узнать цену, описание или заказать?{suffix}"
        sentiment = analyze_sentiment(replica)
        suffix = " Отлично, давай продолжим! 😊" if sentiment == 'positive' else " Не переживай, уточним! 😊" if sentiment == 'negative' else ""
        return f"Пожалуйста, уточните название светильника или категорию.{suffix}"

    async def _process_waiting_for_target(self, replica, context):
        """Обрабатывает состояние WAITING_FOR_TARGET."""
        target = extract_target(replica)
        if target:
            context.user_data['state'] = BotState.NONE.value
            return self._handle_filter_products(target, None, None, context)
        sentiment = analyze_sentiment(replica)
        suffix = " В хорошем настроении? 😊" if sentiment == 'positive' else " Не переживай, уточним! 😊" if sentiment == 'negative' else ""
        return f"Укажите, для чего светильник, например, 'для гостиной' или 'для кухни'.{suffix}"

    async def _process_waiting_for_intent(self, replica, context):
        """Обрабатывает состояние WAITING_FOR_INTENT."""
        product_name = extract_product_name(replica)
        if product_name and product_name in CONFIG['products']:
            context.user_data['current_product'] = product_name
        else:
            product_name = context.user_data.get('current_product', 'светильник')

        intent = self.classify_intent(replica)
        if intent in [Intent.PRODUCT_PRICE.value, Intent.PRODUCT_AVAILABILITY.value, Intent.PRODUCT_INFO.value,
                      Intent.ORDER_PRODUCT.value]:
            context.user_data['state'] = BotState.NONE.value
            return await self._get_product_response(intent, product_name, replica, context)
        if intent == Intent.YES.value:
            if product_name:
                context.user_data['state'] = BotState.NONE.value
                sentiment = analyze_sentiment(replica)
                suffix = " Рад твоему настроению! 😊" if sentiment == 'positive' else " Давай поднимем настроение! 😊" if sentiment == 'negative' else ""
                return f"Цена на {product_name} — {CONFIG['products'][product_name]['price']} рублей. Что ещё интересует?{suffix}"
        if intent == Intent.NO.value:
            context.user_data['current_product'] = None
            context.user_data['state'] = BotState.NONE.value
            sentiment = analyze_sentiment(replica)
            suffix = " Отлично, продолжаем! 😊" if sentiment == 'positive' else " Не грусти, найдем другой! 😊" if sentiment == 'negative' else ""
            return f"Хорошо, какой светильник обсудим теперь?{suffix}"
        sentiment = analyze_sentiment(replica)
        suffix = " В хорошем настроении? 😊" if sentiment == 'positive' else " Не переживай, найдем что-то яркое! 😊" if sentiment == 'negative' else ""
        return f"Что хотите узнать про {product_name}: цену, описание или заказать?{suffix}"

    async def process(self, replica, context):
        """Обрабатывает запрос пользователя."""
        stats = Stats(context)
        if not is_meaningful_text(replica):
            answer = self.get_failure_phrase(replica)
            self._update_context(context, replica, answer)
            stats.add(ResponseType.FAILURE.value, replica, answer, context)
            return answer

        target = extract_target(replica)
        price = extract_price(replica)
        product_category = extract_product_category(replica)
        if target or price:
            answer = self._handle_filter_products(target, price, product_category, context)
            self._update_context(context, replica, answer, Intent.FILTER_PRODUCTS.value)
            stats.add(ResponseType.INTENT.value, replica, answer, context)
            return answer

        state = context.user_data.get('state', BotState.NONE.value)
        logger.info(
            f"Processing: replica='{replica}', state='{state}', last_intent='{context.user_data.get('last_intent')}'")

        if state == BotState.WAITING_FOR_PRODUCT.value:
            answer = await self._process_waiting_for_product(replica, context)
        elif state == BotState.WAITING_FOR_TARGET.value:
            answer = await self._process_waiting_for_target(replica, context)
        elif state == BotState.WAITING_FOR_INTENT.value:
            answer = await self._process_waiting_for_intent(replica, context)
        else:
            answer = await self._process_none_state(replica, context)

        self._update_context(context, replica, answer)
        stats.add(ResponseType.INTENT.value if self.classify_intent(
            replica) else ResponseType.GENERATE.value if 'dialogues.txt' in answer else ResponseType.FAILURE.value,
                  replica, answer, context)
        return answer

# Голос в текст
def voice_to_text(voice_file):
    recognizer = sr.Recognizer()
    try:
        import signal
        def signal_handler(signum, frame):
            raise TimeoutError("Speech recognition timed out")

        signal.signal(signal.SIGALRM, signal_handler)
        signal.alarm(5)  # Таймаут 5 секунд
        audio = AudioSegment.from_ogg(voice_file)
        audio.export('voice.wav', format='wav')
        with sr.AudioFile('voice.wav') as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data, language='ru-RU')
        return text
    except (sr.UnknownValueError, sr.RequestError, TimeoutError, Exception) as e:
        logger.error(f"Ошибка распознавания голоса: {e}\n{traceback.format_exc()}")
        return None
    finally:
        signal.alarm(0)
        if os.path.exists('voice.wav'):
            os.remove('voice.wav')

# Текст в голос
def text_to_voice(text):
    if not text:
        return None
    try:
        tts = gTTS(text=text, lang='ru')
        voice_file = 'response.mp3'
        tts.save(voice_file)
        return voice_file
    except Exception as e:
        logger.error(f"Ошибка синтеза речи: {e}\n{traceback.format_exc()}")
        return None

# Telegram-обработчики
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    answer = CONFIG['start_message']
    context.user_data['last_bot_response'] = answer
    context.user_data['last_intent'] = Intent.HELLO.value
    await update.message.reply_text(answer)

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    answer = CONFIG['help_message']
    context.user_data['last_bot_response'] = answer
    context.user_data['last_intent'] = 'help'
    await update.message.reply_text(answer)

async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    stats = context.user_data.get('stats', {ResponseType.INTENT.value: 0, ResponseType.GENERATE.value: 0,
                                            ResponseType.FAILURE.value: 0})
    answer = (
        f"Статистика:\n"
        f"Обработано намерений: {stats[ResponseType.INTENT.value]}\n"
        f"Ответов из диалогов: {stats[ResponseType.GENERATE.value]}\n"
        f"Неудачных запросов: {stats[ResponseType.FAILURE.value]}"
    )
    await update.message.reply_text(answer)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    if not user_text:
        answer = "Пожалуйста, отправьте текст."
        context.user_data['last_bot_response'] = answer
        await update.message.reply_text(answer)
        return
    bot = context.bot_data.setdefault('bot', Bot())
    answer = await bot.process(user_text, context)  # Асинхронный вызов
    if answer is not None:  # Проверяем, не отправлено ли фото
        await update.message.reply_text(answer)

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    voice = update.message.voice
    bot = context.bot_data.setdefault('bot', Bot())
    try:
        voice_file = await context.bot.get_file(voice.file_id)
        await voice_file.download_to_drive('voice.ogg')
        text = voice_to_text('voice.ogg')
        if text:
            answer = await bot.process(text, context)  # Асинхронный вызов
            voice_response = text_to_voice(answer)
            if voice_response:
                with open(voice_response, 'rb') as audio:
                    await update.message.reply_voice(audio)
                os.remove(voice_response)
            else:
                if answer is not None:  # Проверяем, не отправлено ли фото
                    await update.message.reply_text(answer)
        else:
            answer = "Не удалось распознать голос. Попробуйте ещё раз."
            context.user_data['last_bot_response'] = answer
            await update.message.reply_text(answer)
    except Exception as e:
        logger.error(f"Ошибка обработки голосового сообщения: {e}\n{traceback.format_exc()}")
        answer = "Произошла ошибка. Попробуйте снова."
        context.user_data['last_bot_response'] = answer
        await update.message.reply_text(answer)
    finally:
        if os.path.exists('voice.ogg'):
            os.remove('voice.ogg')

def run_bot():
    if not TOKEN:
        raise ValueError("TELEGRAM_TOKEN не найден")
    app = ApplicationBuilder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("stats", stats_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    logger.info("Бот для продажи светильников запускается...")
    app.run_polling()

if __name__ == '__main__':
    run_bot()