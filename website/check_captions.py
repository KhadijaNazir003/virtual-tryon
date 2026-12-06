import sqlite3
for row in sqlite3.connect("instance/tryon.db").execute("select name, hem, caption from garments order by id"):
    print(row)