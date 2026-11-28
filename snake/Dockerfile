FROM golang:1.24-alpine AS build
WORKDIR /src
COPY . .
RUN CGO_ENABLED=0 go build -o /snake .

FROM alpine:3.20
COPY --from=build /snake /snake
ENV PORT=8000
EXPOSE 8000
CMD ["/snake"]
