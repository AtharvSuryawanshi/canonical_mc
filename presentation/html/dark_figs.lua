-- Dark mode for figures (key D, _theme.html): for every image assets/NAME.EXT that has a twin assets/NAME_dark.EXT,
-- emit both, classed only-light / only-dark (style.css shows one of them). Images with no twin are left alone and
-- sit on a light tile in dark mode. So a slide names its figure once; the dark twin is picked up automatically.
local dir
function Image(img)
  dir = dir or pandoc.path.directory(quarto.doc.input_file)
  local stem, ext = img.src:match("^(.*)%.(%w+)$")
  if not stem or stem:match("_dark$") then return nil end
  local dsrc = stem .. "_dark." .. ext
  local f = io.open(pandoc.path.join({dir, dsrc}), "r")
  if not f then return nil end
  f:close()
  local light, dark = img:clone(), img:clone()
  light.classes:insert("only-light")
  dark.src = dsrc
  dark.classes:insert("only-dark")
  return {light, dark}
end
