from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.gridlayout import GridLayout
import os
import math
import datetime
import json


def make_train_program(height, weight, percent):
    return {"приседания": 100, "отжимания": 100, "пресс": 100, "бег": 10}


class Mobile_Trainer(App):
    def build(self):
        self.layout = BoxLayout(orientation='vertical', spacing=10, padding=10)

        if self.should_ask_parameters():
            self.show_input_screen()
        else:
            if self.load_train_program_from_file():
                self.show_exercises_menu(None)
            else:
                self.show_input_screen()

        return self.layout

    def should_ask_parameters(self):
        if not os.path.exists("last_parameters_date.txt"):
            return True

        try:
            with open("last_parameters_date.txt", "r", encoding="utf-8") as file:
                last_date_str = file.read().strip()
                if not last_date_str:
                    return True

                last_date = datetime.datetime.strptime(last_date_str, "%Y-%m-%d").date()
                current_date = datetime.datetime.now().date()
                days_passed = (current_date - last_date).days

                return days_passed >= 7
        except:
            return True

    def save_current_date(self):
        current_date = datetime.datetime.now().strftime("%Y-%m-%d")
        with open("last_parameters_date.txt", "w", encoding="utf-8") as file:
            file.write(current_date)

    def load_train_program_from_file(self):
        if os.path.exists("train_program.txt") and os.path.getsize("train_program.txt") > 0:
            try:
                with open("train_program.txt", "r", encoding="utf-8") as file:
                    content = file.read().strip()
                    if content:
                        self.train_program = eval(content)
                        return True
            except:
                pass
        return False

    def show_input_screen(self):
        self.layout.clear_widgets()

        info_label = Label(
            text='Обновите ваши параметры\n(данные обновляются раз в 7 дней)',
            size_hint=(1, 0.2)
        )
        self.layout.add_widget(info_label)

        self.text_input = TextInput(
            hint_text='Введите рост, вес, процент жира через запятую',
            size_hint=(1, 0.6)
        )
        self.layout.add_widget(self.text_input)

        self.button = Button(text='Сохранить параметры и получить программу', size_hint=(1, 0.2))
        self.button.bind(on_press=self.on_button_click)
        self.layout.add_widget(self.button)

    def on_button_click(self, instance):
        try:
            input_text = self.text_input.text.strip()
            if not input_text:
                return

            data_parts = input_text.split(",")
            if len(data_parts) != 3:
                return

            height, weight, percent = map(int, data_parts)
            self.train_program = make_train_program(height, weight, percent)

            with open("train_program.txt", "w", encoding="utf-8") as file:
                file.write(str(self.train_program))

            self.save_current_date()
            self.show_train_program()

        except ValueError:
            pass

    def show_train_program(self):
        self.layout.clear_widgets()

        program_text = "Ваша программа тренировок:\n\n"
        for exercise, value in self.train_program.items():
            program_text += f"{exercise}: {value} раз\n"

        program_label = Label(text=program_text, size_hint=(1, 0.6))
        self.layout.add_widget(program_label)

        start_button = Button(text='Начать тренировку', size_hint=(1, 0.2))
        start_button.bind(on_press=self.show_exercises_menu)
        self.layout.add_widget(start_button)

    def show_exercises_menu(self, instance):
        self.layout.clear_widgets()

        exercises_count = len(self.train_program)
        cols = math.ceil(math.sqrt(exercises_count))

        grid = GridLayout(cols=cols, spacing=10, size_hint=(1, 1))

        for exercise in self.train_program.keys():
            btn = Button(text=exercise.capitalize())
            btn.bind(on_press=lambda x, ex=exercise: self.show_exercise_detail(ex))
            grid.add_widget(btn)

        self.layout.add_widget(grid)

    def show_exercise_detail(self, exercise):
        self.layout.clear_widgets()

        detail_label = Label(
            text=f"{exercise.capitalize()}\n\nКоличество: {self.train_program[exercise]} раз",
            size_hint=(1, 0.6)
        )
        self.layout.add_widget(detail_label)

        back_button = Button(text='Назад к упражнениям', size_hint=(1, 0.2))
        back_button.bind(on_press=lambda x: self.show_exercises_menu(None))
        self.layout.add_widget(back_button)


if __name__ == "__main__":
    Mobile_Trainer().run()