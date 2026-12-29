FROM node:24-alpine
WORKDIR /app
COPY package.json server.js lib.js admin.js style.css gpus.json nvidia.json ./
ENV NODE_ENV=production HOST=0.0.0.0 PORT=8083 DATABASE=/data/results.sqlite
EXPOSE 8083
# Node may read the app and write its database, and start nothing.
CMD ["node", "--permission", "--allow-fs-read=/app", "--allow-fs-read=/data", "--allow-fs-write=/data", "server.js"]
