# Pictures: references, places, garments

What makes a good reference, and how to get one.

- A character's references: one clean, well-lit picture of the whole figure and one of the face. A crop that shows
  a bystander brings the bystander into every shot it is handed to; `cut_reference` says so when it happens.
- From a photograph: put it in the member's `photos/` and `cut_reference` with the member and the role (face, body,
  view, object, environment). The draft does this for every photograph.
- From words alone: a member with no picture is drawn from its card by `make` on its folder. Better traits make a
  better drawing.
- From the web: `search_images` shows a numbered sheet; `fetch_image` with `save_to` keeps one in the project.
- A clean place: `make_picture` of the place with nobody in it, `save_to: locations/<id>/environment.png`; or
  `plate: true` in the location's file to have its picture emptied of people.
- A garment: a picture of the garment alone on a plain backdrop in `<member>/wardrobe/<name>.png`, named by a look's
  `garment`.
- Plates and looks are drawn by `settings.edit_image.engine` in `project.md`. `minimax-h3` plays each change out as a
  3 s clip from the photo and keeps the last frame: about 2.5 minutes a picture, and the pose may settle differently.
- `make_picture` takes `photos` as references; describe what to draw in plain words in `idea`. A picture put at a
  made thing's name is given: used as it is and never remade until deleted.
- Big pictures are handed over resized: a face at most 512×640, a body, view or object about 0.3 MP, a place about
  0.8 MP, never above the canvas.
