import io
import unittest

from scripts.translation_lines import checked_translation, serve_lines


class TranslationLines(unittest.TestCase):
    def test_task_identifiers_and_board_name(self):
        source = "Kanboard: Task Id %d"
        valid = "Kanboard дээрх ажлын ID %d"
        self.assertEqual(checked_translation(source, valid), valid)
        for part in ("Kanboard", "ID", "%d"):
            for replacement in ("", "Other", part + " " + part):
                self.assertFalse(checked_translation(source, valid.replace(part, replacement)))
        self.assertTrue(checked_translation("Task Ideas", "Ажлын санаанууд"))
        self.assertFalse(checked_translation("Task ID", "Ажлын Id"))

    def test_repository_and_reserved_wiki_names(self):
        source = "Read Gitea notes on Git and '_Sidebar'"
        valid = "Gitea-аас Git болон '_Sidebar' тухай унших"
        self.assertEqual(checked_translation(source, valid), valid)
        for name in ("Gitea", "Git ", "'_Sidebar'"):
            for change in ("", name.lower(), "Other"):
                self.assertFalse(checked_translation(source, valid.replace(name, change)))
        for name in ("'Home'", "'_Footer'"):
            self.assertFalse(checked_translation("Rename " + name, "Нэр өөрчлөх"))
        self.assertTrue(checked_translation("Home page", "Нүүр хуудас"))
        self.assertTrue(checked_translation("Ctrl+Home", "Ctrl+Home дарна уу"))

    def test_preserve_developer_names_and_uppercase_identifiers(self):
        for name in ("API", "GraphQL", "JavaScript", "Hoppscotch", "Interceptor", "APP_API_URL"):
            with self.subTest(name=name):
                source = "Check " + name
                valid = name + " шалгах"
                self.assertEqual(checked_translation(source, valid), valid)
                self.assertFalse(checked_translation(source, name.lower() + " шалгах"))
                self.assertFalse(checked_translation(source, "Шалгах"))
        self.assertFalse(checked_translation("Set APP_API_URL", "APP_URL тохируулах"))
        self.assertTrue(checked_translation("GraphQL settings", "GraphQL-ийн тохиргоо"))

    def test_document_and_sync_labels(self):
        for name in ("Penpot", "Syncthing", "PDF"):
            source = name + " viewer"
            self.assertTrue(checked_translation(source, name + "-ийн цонх"))
            for bad in ("Other", name.lower(), name + "2", name + " " + name):
                with self.subTest(name=name, bad=bad):
                    self.assertFalse(checked_translation(source, bad + " цонх"))
        source = "Save copies (.svg + .json)"
        self.assertTrue(checked_translation(source, "Хуулбар хадгалах (.svg + .json)"))
        for bad in (".svg - .json", ".svg .json", ".json + .svg", ".svg + .js",
                    ".svg + .json", "(.svg + .JSON)"):
            with self.subTest(bad=bad):
                self.assertFalse(checked_translation(source, "Хадгалах " + bad))
        self.assertFalse(checked_translation(source, "Хадгалах (.svg - .json)"))

    def test_image_formats_are_ordered_and_case_sensitive(self):
        source = "Choose a format (GIF, WebP or TIFF)"
        valid = "Формат сонгох (GIF, WebP эсвэл TIFF)"
        self.assertEqual(checked_translation(source, valid), valid)
        for change in ("TIFF", "webp", "WebP2", "WebP, WebP", ""):
            with self.subTest(change=change):
                self.assertFalse(checked_translation(source, valid.replace("WebP", change)))
        self.assertFalse(checked_translation(source, "Формат сонгох (WebP, GIF эсвэл TIFF)"))
        self.assertFalse(checked_translation("Save image", "GIF зураг хадгалах"))

    def test_preserve_storage_and_transfer_rate(self):
        for value in ("%.1f", "2.5", "{rate}"):
            for unit in ("MB", "МБ", "ГБ", "KB"):
                speed = f"{value} {unit}/s"
                target = f"Хурд {speed}"
                self.assertEqual(checked_translation("Rate " + speed, target), target)
                for change in ("", "/S", "/s/s", "/min", "/sX", " /s"):
                    bad = target.replace("/s", change)
                    self.assertFalse(checked_translation("Rate " + speed, bad))
                self.assertFalse(checked_translation("Size " + speed[:-2], target))
        self.assertFalse(checked_translation("File 5 МБ", "Файл 5 ГБ"))
        self.assertFalse(checked_translation("Size 2 МБ, free 1 ГБ", "Хэмжээ 2 ГБ, сул 1 МБ"))
        self.assertFalse(checked_translation("Size in MB", "Хэмжээ GB-аар"))
        self.assertTrue(checked_translation("Size in MB", "Хэмжээ MB-аар"))

    def test_browser_address_labels(self):
        for name, other in (("URL", "URI"), ("URI", "URL")):
            source = f"Enter {name}"
            self.assertTrue(checked_translation(source, name + " оруулах"))
            for altered in ("", other, name.lower(), "X" + name, name + " " + name):
                self.assertFalse(checked_translation(source, altered + " оруулах"))
        self.assertTrue(checked_translation("Curl the edge", "Ирмэгийг нугалах"))

    def test_model_wrappers_never_reach_the_translation_stream(self):
        bad = ["<think>тайлбар</think>Хадгалах", "</think>Хадгалах",
               "<THINK>Хадгалах", "Хадгалах<|im_end|>", "<|im_start|>assistant Хадгалах",
               "```Хадгалах```", "Хадгалах```", "Хадгалах<|endoftext|>"]
        replies = iter(bad + ["Хадгалах"])
        out = io.StringIO()
        serve_lines(io.StringIO("Save\n" * (len(bad) + 1)), out, lambda _: next(replies),
                    input_bytes=32, output_bytes=256)
        self.assertEqual(out.getvalue(), "\n" * len(bad) + "Хадгалах\n")
        self.assertEqual(checked_translation("Use < or >", "< эсвэл > ашиглах"),
                         "< эсвэл > ашиглах")

    def test_system_and_image_terms_survive_translation(self):
        for label, other in (("HTTP", "HTTPS"), ("HTTPS", "HTTP"), ("ID", "IP"),
                             ("RSS", "RAM"), ("libgtop", "libtop"), ("JPEG", "PNG"),
                             ("PNG", "JPEG"), ("OK", "Cancel")):
            with self.subTest(label=label):
                source = "Check " + label
                target = label + " шалгах"
                self.assertEqual(checked_translation(source, target), target)
                for bad in ("", other, label.swapcase(), label + " " + label, "A" + label):
                    self.assertFalse(checked_translation(source, bad + " шалгах"))
        self.assertTrue(checked_translation("Grid width", "Торны өргөн"))
        self.assertFalse(checked_translation("JPEG to PNG", "PNG-ээс JPEG рүү"))
        self.assertTrue(checked_translation("Save PNG (Ctrl+S)", "PNG хадгалах (Ctrl+S)"))

    def test_image_viewer_title_is_one_name(self):
        for title in ("Eye of Gnome", "Eye of GNOME"):
            source = "Open " + title
            same = title + " нээх"
            self.assertEqual(checked_translation(source, same), same)
            target = "Eye of GNOME-ийн цонх нээх"
            self.assertEqual(checked_translation(source, target), target)
            for bad in ("GNOME", "Eye", "Eye of KDE", "Eye of GNOME GNOME", ""):
                self.assertFalse(checked_translation(source, bad + " нээх"))
        self.assertTrue(checked_translation("A garden gnome", "Цэцэрлэгийн одой"))

    def test_printf_length_and_conversion_are_one_token(self):
        for fmt in ("%ld", "%lld", "%zu", "%hd", "%hhu", "%ls", "%08lx", "%2$.3Lf"):
            source = "Size: " + fmt
            target = "Хэмжээ: " + fmt
            self.assertEqual(checked_translation(source, target), target)
            for bad in ("%", "%lu", "%d", "%l", ""):
                with self.subTest(fmt=fmt, bad=bad):
                    self.assertFalse(checked_translation(source, "Хэмжээ: " + bad))
        self.assertFalse(checked_translation("Values %ld, %lu", "Утга %lu, %ld"))
        self.assertTrue(checked_translation("Values %2$ld, %1$lu", "Утга %1$lu, %2$ld"))

    def test_desktop_names_and_mime(self):
        for source, label in (("GNOME settings", "GNOME"), ("Start Metacity", "Metacity"), ("Restart Nautilus", "Nautilus"),
                              ("Read MIME", "MIME"), ("Select mime type", "MIME")):
            target = f"{label} шалгах"
            self.assertEqual(checked_translation(source, target), target)
            for wrong in ("", "MINE", label + " " + label):
                self.assertFalse(checked_translation(source, target.replace(label, wrong)))
        self.assertTrue(checked_translation("They mime", "Тэд дуурайдаг"))

    def test_editing_keys_are_not_interchangeable(self):
        for key, other in (("Delete", "Backspace"), ("Backspace", "Delete")):
            target = f"{key} товчийг дар"
            for source in (f"Press {key}", f"Map the {key} key", f"Reset ({key})"):
                with self.subTest(source=source):
                    self.assertEqual(checked_translation(source, target), target)
                    for wrong in ("", other, key.lower(), key + " " + key, "Ctrl+" + key):
                        self.assertFalse(checked_translation(source, target.replace(key, wrong)))
        self.assertTrue(checked_translation("Press Backspace or Delete", "Backspace эсвэл Delete дар"))
        self.assertFalse(checked_translation("Press Backspace or Delete", "Delete эсвэл Backspace дар"))
        self.assertTrue(checked_translation("Press Ctrl+Delete", "Ctrl+Delete дар"))
        for verb in ("Delete", "Delete a row", "Click to delete all"):
            self.assertTrue(checked_translation(verb, "Устгах"))

    def test_database_and_connection_names(self):
        for label in ("SSL", "SQL", "MySQL", "InnoDB"):
            source = f"Check {label}"
            target = f"{label}-ийн төлөвийг шалгах"
            self.assertEqual(checked_translation(source, target), target)
            for other in ("", label.lower(), "DB", label + " " + label):
                self.assertFalse(checked_translation(source, target.replace(label, other)))
        for bad in ("SQL ашиглах", "SSL ашиглах", "SSL болон SQL ашиглах"):
            self.assertFalse(checked_translation("Use SQL and SSL", bad))
        self.assertFalse(checked_translation("Check SQL", "MySQL шалгах"))
        self.assertFalse(checked_translation("Check SSL", "SQL шалгах"))
        self.assertFalse(checked_translation("Check SQL", "NoSQL шалгах"))

    def test_zero_based_argument_is_atomic(self):
        source = "Offset %0 by %1"
        good = "%0 утгыг %1 нэгжээр шилжүүлэх"
        self.assertEqual(checked_translation(source, good), good)
        for marker in ("% 0", "%\u00a00", "0%", "%", "%00", "%0 %0", ""):
            self.assertFalse(checked_translation(source, good.replace("%0", marker)))
        self.assertFalse(checked_translation(source, "%1 утгыг %0 нэгжээр шилжүүлэх"))
        self.assertFalse(checked_translation("Width %08d", "Өргөн %0 8d"))

    def test_technical_labels_and_encoding_are_preserved(self):
        for label, changed in (("CSS", "HTML"), ("JSX", "TSX"), ("OBJ", "FBX"),
                               ("UTF-16", "ANSI-16"), ("UTF-8", "8"), ("UTF-32LE", "UTF-32BE")):
            with self.subTest(label=label):
                source = f"Check {label}"
                good = f"{label}-г шалгах"
                self.assertEqual(checked_translation(source, good), good)
                for other in ("", label.lower(), changed, label + " " + label):
                    self.assertFalse(checked_translation(source, f"{other} шалгах"))
        self.assertEqual(checked_translation("Load OBJECT", "Объект ачаалах"), "Объект ачаалах")

    def test_go_value_placeholder_preserves_verb_flags_and_position(self):
        for fmt in ("%v", "%+v", "%#v", "%08.2v"):
            source = f"Read %s: {fmt}"
            good = f"%s унших: {fmt}"
            self.assertEqual(checked_translation(source, good), good)
            for replacement in ("%", "%w", "%V", "%d", "", fmt + fmt):
                self.assertEqual(checked_translation(source, f"%s унших: {replacement}"), "")
            self.assertEqual(checked_translation(source, f"{fmt} унших: %s"), "")
        self.assertEqual(checked_translation("Read %+v", "Унших %v"), "")

    def test_archive_labels_are_atomic(self):
        source = "Select (ZIP) or (TAR.GZ)"
        good = "(ZIP) эсвэл (TAR.GZ) сонгох"
        self.assertEqual(checked_translation(source, good), good)
        for bad in ("(RAR) эсвэл (TAR.GZ)", "(ZIP) эсвэл (ABC.GZ)",
                    "(TAR.GZ) эсвэл (ZIP)", "(ZIP) эсвэл TAR.GZ",
                    "(zip) эсвэл (TAR.GZ)", "(ZIP) эсвэл (ZIP) (TAR.GZ)"):
            self.assertEqual(checked_translation(source, bad), "")
        self.assertEqual(checked_translation("Zip the folder", "Хавтас шахах"), "Хавтас шахах")

    def test_uv_channel_is_not_just_a_number(self):
        for src, good, bad in (
            ("Select UV", "UV-г сонгох", "Сонгох"),
            ("Edit UVs", "UV засах", "uv засах"),
            ("Select UV1", "UV1-ийг сонгох", "XY1-ийг сонгох"),
            ("Show UV2", "UV2-г үзэх", "UV 2 харах"),
            ("UV1 to UV2", "UV1-ээс UV2 руу", "UV2-оос UV1 рүү"),
            ("UV map", "UV зураг", "UV UV зураг"),
        ):
            with self.subTest(src=src):
                self.assertEqual(checked_translation(src, good), good)
                self.assertFalse(checked_translation(src, bad))
        self.assertTrue(checked_translation("SUV", "Машин"))

    def test_mesh_types_can_move_but_not_change(self):
        source = "Add ArrayMesh to MeshInstance3D"
        good = "MeshInstance3D-д ArrayMesh нэмэх"
        self.assertEqual(checked_translation(source, good), good)
        for bad in (good.replace("MeshInstance3D", "StaticBody3D"),
                    good.replace("ArrayMesh", ""), good.replace("ArrayMesh", "Arraymesh"),
                    good + " ArrayMesh"):
            self.assertFalse(checked_translation(source, bad))

    def test_parenthesized_sql_clause(self):
        source = "Group (GROUP BY)"
        good = "Бүлэг (GROUP BY)"
        self.assertEqual(checked_translation(source, good), good)
        for bad in ("Бүлэг", "Бүлэг (ORDER BY)", "Бүлэг GROUP BY",
                    "Бүлэг (GROUP BY) (GROUP BY)", "Бүлэг (Group By)"):
            self.assertEqual(checked_translation(source, bad), "")
        self.assertEqual(checked_translation("Group by type", "Төрлөөр бүлэглэх"),
                         "Төрлөөр бүлэглэх")

    def test_coordinate_and_encoding_labels(self):
        for source, ok, wrong in [
            ("Save ASCII", "ASCII хадгалах", "хадгалах"),
            ("Read ASCII", "ASCII унших", "ascii унших"),
            ("Select X", "X сонгох", "Y сонгох"),
            ("Swap X/Z", "X ба Z солих", "Z ба X солих"),
            ("I,J,K (axes)", "I,J,K (тэнхлэгүүд)", "I,K (тэнхлэгүүд)"),
            ("Hold SHIFT", "SHIFT дар", "дар"),
            ("Make B-spline", "B-сплайн зурах", "сплайн зурах"),
            ("u/v directions", "u/v чиглэлүүд", "v/u чиглэлүүд"),
            ("v direction", "v чиглэл", "u чиглэл"),
            ("u-Direction", "u чиглэл", "v чиглэл"),
            ("v-Direction", "v чиглэл", "чиглэл"),
            ("Formula (=)", "Томьёо (=)", "Томьёо"),
            ("Press SHIFT+Z", "SHIFT+Z дар", "SHIFT Z дар"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(checked_translation(source, ok), ok)
                self.assertEqual(checked_translation(source, wrong), "")
        for phrase in ("Shift left", "The XYZ plane", "Read ASCIIcode", "I agree"):
            self.assertTrue(checked_translation(phrase, "жишээ"))

    def test_spreadsheet_format_and_qt_arguments(self):
        for marker in ("CSV", "%n", "%Ln", "%1", "%L99"):
            source = "Show " + marker
            answer = marker + " харуулах"
            self.assertEqual(checked_translation(source, answer), answer)
            for other in ("", "%", marker.swapcase(), marker.replace("%", "% "), marker + " " + marker):
                if other != marker:
                    self.assertEqual(checked_translation(source, other + " харуулах"), "")
        self.assertFalse(checked_translation("Export CSV", "TSV экспортлох"))
        self.assertFalse(checked_translation("Insert %n rows", "%%n мөр нэмэх"))
        self.assertFalse(checked_translation("Insert %n rows", "%1 мөр нэмэх"))
        self.assertEqual(checked_translation("Done 50%", "Дууссан 50%"), "Дууссан 50%")
        self.assertEqual(checked_translation("Value %1$d", "Утга %1$d"), "Утга %1$d")

    def test_preserve_drawing_formats_and_unit_labels(self):
        for label, replacement in [("[mm]", "[cm]"), ("[MPa]", "[Pa]"),
                                   ("2 MPa", "2 kPa"), ("DXF", "SVG"), ("BIM", "Bim"),
                                   ("ASMT", "DXF"), ("3D", "3"), ("Del", "Esc"), ("*.txt", ".txt")]:
            with self.subTest(label=label):
                source = "Show " + label
                target = "Харуулах " + label
                self.assertEqual(checked_translation(source, target), target)
                self.assertFalse(checked_translation(source, "Харуулах"))
                self.assertFalse(checked_translation(source, "Харуулах " + replacement))
        self.assertFalse(checked_translation("A [mm], B [cm]", "А [cm], Б [mm]"))
        self.assertFalse(checked_translation("DXF then SVG", "SVG дараа нь DXF"))
        self.assertFalse(checked_translation("*.txt then *.csv", "*.csv дараа нь *.txt"))
        self.assertEqual(checked_translation("DXFile", "Зураг"), "Зураг")

    def test_enter_key_identity_and_order(self):
        for source in ("Press Enter to apply", "Hit Enter", "Use the Enter key",
                       "Apply (Enter)", "Press the Enter key"):
            with self.subTest(source=source):
                good = "Enter дарна уу"
                self.assertEqual(checked_translation(source, good), good)
                for bad in ("Товч дарна уу", "Delete дарна уу", "enter дарна уу",
                            "Enter Enter дарна уу", "Ctrl+Enter дарна уу"):
                    self.assertEqual(checked_translation(source, bad), "")
        self.assertEqual(checked_translation("Press Enter then Ctrl+S", "Ctrl+S дараа Enter"), "")
        self.assertEqual(checked_translation("Press Esc or Enter", "Esc дар"), "")

    def test_enter_verb_and_chord(self):
        for source, good in [
            ("Enter your name", "Нэрээ оруулна уу"),
            ("Enter text and press Enter", "Текст оруулаад Enter дар"),
            ("Press Ctrl+Enter", "Ctrl+Enter дарна уу"),
            ("Press Esc or Enter", "Esc эсвэл Enter дар"),
            ("Press F1 then enter a name", "F1 дараад нэр оруул"),
            ("Enter a value", "Утга оруул"),
        ]:
            self.assertEqual(checked_translation(source, good), good)

    def test_metric_unit_identity(self):
        for unit, other in [("kg", "km"), ("км", "кг"), ("кг", "км"), ("km", "kg")]:
            with self.subTest(unit=unit):
                source = "Limit: 8 " + unit
                target = "Хязгаар: 8 " + unit
                self.assertEqual(checked_translation(source, target), target)
                for bad in ("Хязгаар: 8 " + other, "Хязгаар: 8", target + "s"):
                    self.assertEqual(checked_translation(source, bad), "")
        self.assertEqual(checked_translation("Weight 3kg", "Жин 3km"), "")
        self.assertEqual(checked_translation("Limit: 4", "Хязгаар: 4 кг"), "")

    def test_symbol_keys_are_part_of_the_shortcut(self):
        for chord in ("Ctrl+,", "Ctrl+.", "Ctrl+/", "Ctrl+\\", "Ctrl+`",
                      "Ctrl+[", "Ctrl+]", "Ctrl+=", "Opt+Shift+/", "Fn+F3"):
            with self.subTest(chord=chord):
                source = f"Show ({chord})"
                target = f"Харуулах ({chord})"
                self.assertEqual(checked_translation(source, target), target)
                for bad in ("Харуулах", target.replace(chord, chord[:-1] + ";"),
                            target.replace(chord, chord + "+A")):
                    self.assertEqual(checked_translation(source, bad), "")

    def test_units_stay_with_values(self):
        for quantity in ("4.2 MB", "25.4 mm", "%.2f mm", "300 dpi", "29.97 fps",
                         "45°", "1920px", "12 pt", "{size} GiB", "4\u00a0GB"):
            with self.subTest(quantity=quantity):
                target = f"Хэмжээ: {quantity}"
                self.assertEqual(checked_translation(f"Size: {quantity}", target), target)
                self.assertEqual(checked_translation(f"Size: {quantity}", target[:-1]), "")
        for source, bad in [
            ("Free 10 MB", "Сул 10 GB"),
            ("Free 10 MB", "Сул 10 Mb"),
            ("Length %.2f mm", "Урт %.2f cm"),
            ("Size 2 GB, free 1 MB", "Хэмжээ 2 MB, сул 1 GB"),
            ("Size {x} px, margin {y} mm", "Хэмжээ {x} mm, зах {y} px"),
            ("Rotate 45°", "Эргүүлэх 45"),
            ("Size 3", "Хэмжээ 3 MB"),
        ]:
            self.assertEqual(checked_translation(source, bad), "")
        self.assertEqual(checked_translation("3 buttons", "3 товч"), "3 товч")

    def test_literal_spreadsheet_errors(self):
        for code in ("#NULL!", "#REF!", "#DIV/0!", "#N/A", "#VALUE!", "#NAME?",
                     "#NUM!", "#CALC!", "#SPILL!"):
            with self.subTest(code=code):
                self.assertEqual(checked_translation(code, code), code)
                self.assertEqual(checked_translation("Error " + code, "Алдаа " + code),
                                 "Алдаа " + code)
                for bad in ("Алдаа", "Алдаа " + code * 2, "Алдаа " + code.lower()):
                    self.assertEqual(checked_translation("Error " + code, bad), "")
        for source, answer in [
            ("Error #REF!", "Алдаа #VALUE!"),
            ("#NULL!", "#NULL! алдаа"),
            ("#NULL!", "#NULL!\n"),
            ("#UNKNOWN!", "#UNKNOWN!"),
            ("Hello", "Hello"),
            ("#REF! then #NULL!", "#NULL! дараа #REF!"),
        ]:
            self.assertEqual(checked_translation(source, answer), "")

    def test_standalone_keys(self):
        for key in ("F1", "F12", "F24", "Esc"):
            target = key + " дарна уу"
            self.assertEqual(checked_translation("Press " + key, target), target)
            self.assertEqual(checked_translation("Press " + key, target[1:]), "")
        self.assertEqual(checked_translation("Escape route", "Гарах зам"), "Гарах зам")
        self.assertEqual(checked_translation("Escalate", "Шилжүүлэх"), "Шилжүүлэх")

    def test_shortcut_preservation(self):
        for chord in ("Ctrl + Shift + P", "Alt\u00a0+Tab", "Control + F5",
                      "Win+Shift + S", "Ctrl++", "Cmd+-", "Ctrl+Alt+Pause"):
            with self.subTest(chord=chord):
                source = f"Show ({chord})"
                target = f"Харуулах ({chord})"
                self.assertEqual(checked_translation(source, target), target)
                for altered in ("Харуулах", target + " " + chord,
                                target.replace("+", "+A+", 1)):
                    self.assertEqual(checked_translation(source, altered), "")

        for source, altered in [
            ("Start Alt + A", "Эхлэх Ctrl + A"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V+X"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V+"),
            ("Paste Ctrl+V", "Буулгах Ctrl+V + X"),
            ("Left Ctrl+L, right Ctrl+R", "Зүүн Ctrl+R, баруун Ctrl+L"),
            ("Show Ctrl + P", "Харуулах Ctrl+P"),
            ("Show Ctrl+K", "Харуулах Ctrl+K"),
        ]:
            self.assertEqual(checked_translation(source, altered), "")

    def test_keep_format(self):
        for source, answer in [
            ("Copy (Ctrl+C)", "Хуулах (Ctrl+C)"),
            ("17% done", "17% дууссан"),
            ("Export {n} items", "{n} зүйл гаргах"),
            ("Retry %s in 15 seconds", "%s-г 15 секундийн дараа дахин оролдох"),
            ("Open {1}.txt", "{1}.txt-г нээх"),
        ]:
            self.assertEqual(checked_translation(source, answer), answer)

    def test_reject_changed_format(self):
        for source, answer in [
            ("Copy (Ctrl+C)", "Хуулах"),
            ("Copy (Ctrl+C)", "Хуулах (Ctrl+Cmd+C)"),
            ("{n} + {n}", "{n} нийлбэр"),
            ("Run %s %d", "Ажиллуулах %d %s"),
            ("Open {1}.txt", "{1}.csv-г нээх"),
            ("30 minutes", "300 минут"),
            ("-5 degrees", "5 хэм"),
            ("Open .zip", ".txt нээх"),
            ("From 3 to 5", "5-аас 3 хүртэл"),
            ("Copy", "Хуулах\nНээх"),
            ("Copy", "Хуулах\u2028Нээх"),
            ("Copy", "Хуулах\u202e"),
        ]:
            self.assertEqual(checked_translation(source, answer), "")

    def test_lines_and_utf8_limits(self):
        sent = []
        def model(text):
            sent.append(text)
            if text == "fail":
                raise ValueError()
            return "хуулбар" if text == "long" else "за"

        inp = io.StringIO("ok\r\nfail\nlong\n\nнэг\nx\ty\nend\n")
        out = io.StringIO()
        serve_lines(inp, out, model, input_bytes=4, output_bytes=4)
        self.assertEqual(sent, ["ok", "fail", "long", "end"])
        self.assertEqual(out.getvalue(), "за\n\n\n\n\n\nза\n")
